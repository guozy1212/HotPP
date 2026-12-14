"""Optional single-GPU capture of Flash training loss and its parameter VJP.

Capture does not own optimizer state. The scalar loss returned to Lightning
propagates any incoming multiplier, including gradient accumulation scaling.
"""
import torch
from torch.autograd.function import once_differentiable

from .loss import Loss, MissingValueLoss, ForceScaledLoss
from .training import TrainingPredictions
from .model.pme import DifferentiablePME


class _StepLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, loss, gradients, *params):
        ctx.save_for_backward(gradients)
        ctx.shapes = tuple(p.shape for p in params)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        (flat,) = ctx.saved_tensors
        values = (flat * scale).split([s.numel() for s in ctx.shapes])
        return (None, None, *(g.view(s) for g, s in zip(values, ctx.shapes)))


class _CapturePredictions(TrainingPredictions):
    def forward(self, data):
        r = torch.zeros_like(data["coordinate"]) if self.strain else data["coordinate"].detach()
        scaling = data.get("scaling")
        targets = []
        if self.forces:
            targets.append(r.requires_grad_())
        if self.strain:
            scaling = scaling.detach().requires_grad_()
            targets.append(scaling)
        total, energy = self.energy(r, scaling, data)
        predictions = {}
        if "energy" in self.properties:
            predictions["energy_p"] = energy
        if targets:
            derivatives = torch.autograd.grad(total, targets, create_graph=True)
            if self.forces:
                predictions["forces_p"] = -derivatives[0]
            if "virial" in self.properties:
                predictions["virial_p"] = -derivatives[-1]
            if "stress" in self.properties:
                predictions["stress_p"] = derivatives[-1] / data["volume"][:, None, None]
        return predictions


class _Bucket:
    """One replay shape. Mesh routing and all training examples remain inputs."""

    def __init__(self, batch, capacity, groups):
        self.capacity = capacity
        self.inputs = {}
        for k, v in batch.items():
            shape = (capacity, *v.shape[1:]) if capacity and k in ("idx_i", "idx_j", "offset") else v.shape
            self.inputs[k] = v.new_empty(shape)
        if capacity:
            # Use a well-defined displacement for inactive edges. Spread them
            # over atoms to avoid a serial tail on one CSR row.
            n = len(batch["coordinate"])
            i = torch.arange(capacity, device=batch["coordinate"].device) % n
            self.inputs["idx_i"].copy_(i)
            self.inputs["idx_j"].copy_(i)
            self.inputs["offset"].zero_()
            self.inputs["offset"][:, 0] = 1.
            self.inputs["_flash_valid"] = batch["coordinate"].new_empty((capacity, 1))
            self.padding = i
            self.prev = 0
        self.groups = [(mesh, *(torch.empty_like(x) for x in routes)) for mesh, *routes in groups]
        self.graph = torch.cuda.CUDAGraph()
        self.update(batch, groups)

    def update(self, batch, groups):
        edges = batch["idx_i"].numel()
        if self.capacity:
            valid = self.inputs["_flash_valid"]
            valid[:edges].fill_(1.)
            valid[edges:].zero_()
            if edges < self.prev:
                tail = slice(edges, self.prev)
                for k in ("idx_i", "idx_j"):
                    self.inputs[k][tail].copy_(self.padding[tail])
                self.inputs["offset"][tail].zero_()
                self.inputs["offset"][tail, 0] = 1.
            self.prev = edges
        for k, v in batch.items():
            target = self.inputs[k]
            if self.capacity and k in ("idx_i", "idx_j", "offset"):
                target = target[:edges]
            target.copy_(v)
        for static, current in zip(self.groups, groups):
            for dst, src in zip(static[1:], current[1:]):
                dst.copy_(src)

    def capture(self, owner):
        # A previous loss can retain its default-stream AccumulateGrad nodes.
        # Give the capture stream independent leaves sharing live storage.
        aliases = {name: p.detach().requires_grad_() for name, p in owner.params.items()}

        def step():
            data = dict(self.inputs)
            predictions = torch.func.functional_call(owner.predictions, aliases, (data,))
            data.update(predictions)
            loss, pieces = owner.loss.get_loss(data, verbose=True)
            derivatives = torch.autograd.grad(loss, tuple(aliases.values()), allow_unused=True)
            self.active = tuple(p for p, g in zip(owner.params.values(), derivatives) if g is not None)
            flat = torch.cat([g.flatten() for g in derivatives if g is not None])
            return (loss.detach(), flat, {k: v.detach() for k, v in pieces.items()},
                    {k: v.detach() for k, v in predictions.items()})

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        if owner.pme is not None:
            old = owner.pme.plan
            owner.pme.plan = old[0], self.groups
        try:
            with torch.cuda.stream(stream):
                step()  # compile kernels, initialise BLAS and FFT on the side stream
            torch.cuda.current_stream().wait_stream(stream)
            # Keep PyTorch's allocator preparation before capture. Many distinct
            # PME meshes can otherwise force a synchronizing free mid-capture.
            with torch.cuda.graph(self.graph, stream=stream):
                self.loss, self.flat, self.pieces, self.predictions = step()
        finally:
            if owner.pme is not None:
                owner.pme.plan = old

    def replay(self):
        self.graph.replay()
        # Never hand out references to graph-owned results. A second forward
        # can legally happen before the caller backpropagates the first one.
        loss = _StepLoss.apply(self.loss.clone(), self.flat.clone(), *self.active)
        return (loss, {k: v.clone() for k, v in self.pieces.items()},
                {k: v.clone() for k, v in self.predictions.items()})


class FlashGraph:
    """Bound capture count. Rare shapes continue on the ordinary Flash path."""

    def __init__(self, runtime):
        model = runtime.model
        main = model.models["main"] if hasattr(model, "models") else model
        self.pme = runtime.long_range[0] if runtime.long_range else None
        if self.pme is not None and type(self.pme.source) is not DifferentiablePME:
            raise ValueError("cudaGraph supports short-range and PME models")
        if hasattr(model, "models") and set(model.models) - {"main", "ground_energy"}:
            raise ValueError("cudaGraph does not support additional potentials")
        self.predictions = _CapturePredictions(model, runtime.properties)
        self.loss = runtime.loss_calculator
        if type(self.loss) not in (Loss, MissingValueLoss, ForceScaledLoss):
            raise ValueError("Use cudaGraph=false for dynamic or custom training losses")
        self.params = {k: p for k, p in self.predictions.named_parameters() if p.requires_grad}
        self.pad = len(runtime.fused_layers) == len(main.en_equivalent_blocks)
        self.buckets = {}
        self.seen = set()
        self.replays = 0
        self.largest_pool = 0

    def __call__(self, batch):
        if torch.distributed.is_initialized():
            raise ValueError("Training cudaGraph is single-GPU only")
        device = batch["coordinate"].device
        if any(not isinstance(t, torch.Tensor) or t.requires_grad or t.device != device
               for t in batch.values()):
            return None
        # Do not change ElementTypeLinear's legacy N == E routing.
        n, e = len(batch["coordinate"]), len(batch["idx_i"])
        padded = self.pad and "offset" in batch and e > 0 and e != n
        groups = self.pme.plan[1] if self.pme else []
        meshes = tuple((g[0].shape, len(g[1]), len(g[2])) for g in groups)
        shapes = tuple(sorted((k, v.dtype, (-1, *v.shape[1:]) if padded
                             and k in ("idx_i", "idx_j", "offset") else tuple(v.shape))
                              for k, v in batch.items()))
        layout = (device, meshes, shapes, tuple(self.loss.weight.items()))
        capacity = 0
        if padded:
            fits = [c for shape, c in self.buckets if shape == layout and e <= c <= max(32, 1.5*e)]
            capacity = min(fits) if fits else ((e + e//8 + 31) // 32) * 32
            if capacity == n:
                capacity += 1
        key = (layout, capacity)
        with torch.cuda.device(device):
            if key not in self.buckets:
                if len(self.buckets) >= 16:
                    return None
                if layout not in self.seen:
                    if len(self.seen) >= 256:
                        self.seen.clear()
                    self.seen.add(layout)
                    return None
                # Leave space for the next ordinary uncaptured step as well.
                free, _ = torch.cuda.mem_get_info(device)
                if free < 2 * self.largest_pool:
                    return None
                before = torch.cuda.memory_reserved(device)
                bucket = _Bucket(batch, capacity, groups)
                bucket.capture(self)
                self.largest_pool = max(self.largest_pool, torch.cuda.memory_reserved(device) - before)
                self.buckets[key] = bucket
            else:
                bucket = self.buckets[key]
                bucket.update(batch, groups)
            self.replays += 1
            return bucket.replay()
