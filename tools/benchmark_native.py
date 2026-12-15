"""Paired short-range energy/force and optional virial benchmark for an already trusted eager model.

Run from the checkout with HotPP installed, for example:
python tools/benchmark_native.py --model /data/best.pt --structure /data/POSCAR \
    --output /data/run.json --windows 6 --repeat 2 2 2 --virial --profile

A full PyTorch object can execute code. Use only trusted training outputs.
The test runs on the current CUDA device. There is no MD integrator in this tool.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def batch(atoms, cutoff, *, with_volume=False):
    from ase.neighborlist import neighbor_list
    import torch
    i, j, image = neighbor_list("ijS", atoms, cutoff, self_interaction=False)
    n = len(atoms)
    data = dict(coordinate=torch.tensor(atoms.positions, dtype=torch.float64),
                offset=torch.tensor(image @ atoms.cell.array, dtype=torch.float64),
                atomic_number=torch.tensor(atoms.numbers, dtype=torch.long),
                idx_i=torch.tensor(i, dtype=torch.long), idx_j=torch.tensor(j, dtype=torch.long),
                batch=torch.zeros(n, dtype=torch.long), n_atoms=torch.tensor([n]),
                scaling=torch.eye(3, dtype=torch.float64)[None])
    if with_volume:
        data["volume"] = torch.tensor([atoms.get_volume()], dtype=torch.float64)
    return data


def memory():
    import torch
    free, total = torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                device_used=total-free)


def errors(result, expected, n, *, volume=None):
    """Normalize energy and virial per atom, stress by V/N, forces per component."""
    import torch
    out = {}
    scales = {"energy": n, "forces": 1}
    if "virial_p" in expected:
        scales["virial"] = n
    if "stress_p" in expected:
        if volume is None or not 0 < volume < math.inf:
            raise ValueError("Stress requires a finite, positive cell volume")
        scales["stress"] = n / volume
    for prop, scale in scales.items():
        k = prop+"_p"
        actual = result[k].detach().double().cpu()
        reference = expected[k]
        if actual.shape != reference.shape:
            raise RuntimeError(f"Wrong {prop} shape")
        delta = (actual-reference)/scale
        absolute = delta.abs().max().item()
        rms = delta.square().mean().sqrt().item()
        denom = reference.square().mean().sqrt().item()/scale
        out[prop] = dict(max_abs=absolute, rms=rms, relative_rms=rms/denom if denom else None)
        limit = 1.e-4 if prop == "energy" else 1.e-3
        if not absolute <= limit:
            raise RuntimeError(f"{prop} failed FP64 comparison: {absolute} > {limit}")
    if "stress" in scales and "virial" in scales:
        torch.testing.assert_close(result["stress_p"].detach().double() * volume,
                                   -result["virial_p"].detach().double(), atol=1e-6, rtol=2e-5)
    return out


def profile(run):
    import torch
    from torch.profiler import profile as record, ProfilerActivity
    with record(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(5):
            run()
        torch.cuda.synchronize()
    kernels = {}
    for event in trace.events():
        if str(event.device_type).endswith("CUDA"):
            kernels[event.name] = kernels.get(event.name, 0.) + event.time_range.elapsed_us()/5000.
    return dict(sorted(kernels.items(), key=lambda pair:-pair[1]))


def compare(model, inputs, routes, windows, seconds, with_profile=False, *,
            virial=False, stress=False, native_workspace_bytes=None):
    """All routes use identical GPU batch values. No copying results inside timed windows."""
    import torch
    from hotpp.inference import PreparedInference
    n = inputs["coordinate"].shape[0]
    torch.set_float32_matmul_precision("highest")
    props = ["energy", "forces"]
    volume = None
    if virial or stress:
        props.append("virial")
    if stress:
        if "volume" not in inputs or inputs["volume"].numel() != 1:
            raise ValueError("Stress requires one cell volume")
        volume = inputs["volume"].item()
        if not 0 < volume < math.inf:
            raise ValueError("Stress requires a finite, positive cell volume")
        props.append("stress")
    m = copy.deepcopy(model).float().cuda().eval().requires_grad_(False)
    frozen = {k: v.detach().cpu().clone() for k,v in m.state_dict().items()}
    data = {k:v.to("cuda", dtype=torch.float32 if v.is_floating_point() else v.dtype)
            for k,v in inputs.items()}
    oracle = copy.deepcopy(model).double().cuda().eval().requires_grad_(False)
    reference = oracle({k:v.cuda() for k,v in inputs.items()}, props, create_graph=False)
    reference = {p+"_p":reference[p+"_p"].detach().cpu() for p in props}
    del oracle
    gc.collect()
    torch.cuda.empty_cache()
    current = torch.cuda.current_device()
    result = dict(n=n, edges=len(data["idx_i"]), degree=len(data["idx_i"])/n,
                  device=torch.cuda.get_device_name(), gpu_index=current, torch=torch.__version__,
                  cuda=torch.version.cuda, baseline="flash", properties=props, routes={},
                  input_sha256=hashlib.sha256(b"".join(x.numpy().tobytes() for x in inputs.values())).hexdigest(),
                  memory_scope="Bytes. Absolute allocator readings include earlier resident routes. "
                               "Device use includes other processes. Native workspace is external to Torch.",
                  timing="Warm GPU " + "+".join(props) + ", synchronized wall time, prebuilt directed physical edges",
                  windows=[])
    runtimes = {}
    calls = {}

    def make(route):
        if route == "eager":
            return lambda: m(dict(data), props, create_graph=False)
        backend = "native_cuda" if route == "native_compensated" else route
        runtime = PreparedInference(m, backend=backend, properties=props,
                                    capacity_multiple=1, capacity_factor=1.,
                                    radial_table=False if route == "fast" else "inline",
                                    compensated=route in ("flash","native_compensated"),
                                    workspace_limit_bytes=(native_workspace_bytes
                                                           if backend == "native_cuda" else None))
        if runtime.backend != backend:
            raise RuntimeError("Wrong runtime")
        runtimes[route] = runtime
        return lambda: runtime(data)

    def time_steps(name, steps):
        call = calls[name]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            call()
        torch.cuda.synchronize()
        return 1000*(time.perf_counter()-start)/steps

    for name in routes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = memory()
        start = time.perf_counter()
        calls[name] = make(name)
        out = calls[name]()
        torch.cuda.synchronize()
        setup = time.perf_counter()-start
        err = errors(out,reference,n,volume=volume)
        del out
        rt = runtimes.get(name)
        native = getattr(rt,"native",None)
        time_steps(name, 12)
        trial = time_steps(name, 5)
        steps = max(3, math.ceil(seconds*1000/trial))
        rec = dict(backend=getattr(rt,"backend","eager"), capacity=getattr(rt,"capacity",None),
                   compensated=getattr(rt,"compensated",False), setup_s=setup,
                   radial_table=getattr(rt,"radial_table",False), pre=err, steps=steps,
                   memory_before=before, memory_ready=memory(),
                   external_workspace=getattr(native,"workspace_bytes",0),
                   torch_peak_allocated=torch.cuda.max_memory_allocated(),
                   torch_peak_reserved=torch.cuda.max_memory_reserved())
        if native:
            rec["library_sha256"]=digest(Path(native._lib._name))
            rec["packed_weight_pairs"]=native._weights.packed
            rec["workspace_limit_bytes"] = native.workspace_limit_bytes
            rec["full_workspace_bytes"] = native.full_workspace_bytes
            rec["retained_layers"] = native.retained_layers
        result["routes"][name] = rec
        print(name, "ready", round(trial,4), "ms", flush=True)

    for rep in range(windows):
        if rep%2 == 0:
            j = (rep//2) % len(routes)
            order = routes[j:]+routes[:j]
        else:
            order = order[::-1]
        row = {k:time_steps(k,result["routes"][k]["steps"]) for k in order}
        result["windows"].append(row)
        print("pair",rep+1,{k:round(v,4) for k,v in row.items()},flush=True)
    for name,rec in result["routes"].items():
        rec["post"] = errors(calls[name](),reference,n,volume=volume)
        rec["captures"] = getattr(runtimes.get(name),"captures",0)
        if name != "eager" and rec["captures"]!=1:
            raise RuntimeError("Unexpected recapture")
        values = [w[name] for w in result["windows"]]
        ms = statistics.median(values)
        rec.update(median_ms=ms, us_atom_step=ms*1000/n, atom_steps_s=n*1000/ms,
                   ms_range=[min(values),max(values)])
        rec["speedups"] = {}
        for other in routes:
            ratios = [w[other]/w[name] for w in result["windows"]]
            rec["speedups"][other] = [min(ratios),statistics.median(ratios),max(ratios)]
        if with_profile:
            rec["kernel_ms"] = profile(calls[name])
    if any(not torch.equal(v.detach().cpu(),frozen[k]) for k,v in m.state_dict().items()):
        raise RuntimeError("Model or buffer mutation")
    result["weights_unchanged"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True,help="Trusted eager torch.save(model) file")
    parser.add_argument("--structure",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeat",nargs=3,type=int,default=(1,1,1))
    parser.add_argument("--routes",nargs="+",choices=("eager","fast","flash","native_cuda","native_compensated"),
                        default=["eager","fast","flash","native_cuda"])
    parser.add_argument("--windows",type=int,default=6)
    parser.add_argument("--seconds",type=float,default=.6)
    parser.add_argument("--virial", action="store_true", help="Time energy, forces and virial together")
    parser.add_argument("--stress", action="store_true", help="Also return stress and check its sign and volume against virial (implies --virial)")
    parser.add_argument("--native-workspace-mib", type=int,
                        help="Cap each native CUDA workspace in MiB, excluding model and I/O")
    parser.add_argument("--profile",action="store_true")
    args = parser.parse_args()
    if (len(args.routes)!=len(set(args.routes)) or "flash" not in args.routes or
            args.windows<2 or args.windows%2 or min(args.repeat)<1 or not 0<args.seconds<math.inf):
        parser.error("Use distinct routes including flash, positive repeat factors and an even window count")
    if args.native_workspace_mib is not None and (
            args.native_workspace_mib < 1 or not {"native_cuda", "native_compensated"}.intersection(args.routes)):
        parser.error("--native-workspace-mib needs a positive size and a native route")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    for name in ("TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","CUDA_CACHE_PATH","XDG_CACHE_HOME"):
        os.environ[name]=str(output.parent/".cache"/name.lower())
    import torch
    import hotpp
    from ase.io import read
    atoms = read(args.structure,index=0).repeat(tuple(args.repeat))
    # Only use an explicitly supplied, trusted model from your own training pipeline.
    model = torch.load(args.model,map_location="cpu",weights_only=False)
    data = batch(atoms,float(model.cutoff),with_volume=args.stress)
    result = compare(model,data,args.routes,args.windows,args.seconds,args.profile,
                     virial=args.virial,stress=args.stress,
                     native_workspace_bytes=(None if args.native_workspace_mib is None
                                             else args.native_workspace_mib * 1024**2))
    root = Path(hotpp.__file__).resolve().parent
    result["source"] = {str(p.relative_to(root)):digest(p) for p in root.rglob("*")
                        if p.suffix in (".py",".cu",".cuh",".h",".cpp")}
    result.update(model=digest(args.model),structure=digest(args.structure),repeat=args.repeat,
                  paired_rounds=args.windows,screening=args.windows<6)
    with output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
