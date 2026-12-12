import torch
import copy
import abc
import numpy as np
from ..utils import EnvPara
from torch.utils.data import Dataset, Sampler
from ase.neighborlist import neighbor_list
from typing import Optional, List, Iterator, Union
import logging
import numpy as np


log = logging.getLogger(__name__)

__all__ = ["AtomsDataset", "atoms_collate_fn", "MaxNodeSampler", "MaxEdgeSampler"]

dataset_mapping = {}


def register_dataset(name: str):
    def decorator(cls):
        dataset_mapping[name] = cls
        return cls

    return decorator


# TODO: offset and scaling for different condition
class AtomsDataset(Dataset, abc.ABC):

    @staticmethod
    def atoms_to_data(
        atoms,
        cutoff,
        properties=["energy", "forces"],
        spin=False,
        ground_energy=None,
        geometry_dtype=None,
    ):
        if geometry_dtype is None:
            geometry_dtype = EnvPara.FLOAT_PRECISION
        dim = len(atoms.get_cell())
        idx_i, idx_j, offset = neighbor_list(
            "ijS", atoms, cutoff, self_interaction=False
        )
        offset = np.array(offset) @ atoms.get_cell()

        data = {
            "atomic_number": torch.tensor(atoms.numbers, dtype=torch.long),
            "idx_i": torch.tensor(idx_i, dtype=torch.long),
            "idx_j": torch.tensor(idx_j, dtype=torch.long),
            "coordinate": torch.tensor(atoms.positions, dtype=geometry_dtype),
            "n_atoms": torch.tensor([len(atoms)], dtype=torch.long),
            "n_edges": torch.tensor([len(idx_i)], dtype=torch.long),
            "offset": torch.tensor(offset, dtype=geometry_dtype),
            "cell": torch.tensor(atoms.get_cell().reshape(1, 3, 3), dtype=EnvPara.FLOAT_PRECISION),
        }

        if spin:
            if "spin" not in atoms.info:
                try:
                    atoms.info["spin"] = atoms.get_magnetic_moments()
                except:
                    atoms.info["spin"] = np.zeros((len(atoms), 3))
            data["spin"] = torch.tensor(
                atoms.info["spin"], dtype=EnvPara.FLOAT_PRECISION
            )

        if "energy" in properties:
            if "energy" not in atoms.info:
                try:
                    atoms.info["energy"] = atoms.get_potential_energy()
                except:
                    pass

        if "forces" in properties:
            if "forces" not in atoms.info:
                try:
                    atoms.info["forces"] = atoms.get_forces(apply_constraint=False)
                except:
                    pass

        if "dipole" in properties:
            if "dipole" not in atoms.info:
                try:
                    atoms.info["dipole"] = atoms.get_dipole_moment()
                except:
                    pass

        if "virial" in properties or "stress" in properties:
            data["scaling"] = torch.eye(dim, dtype=EnvPara.FLOAT_PRECISION).unsqueeze(0)
            if "stress" in properties:
                data["volume"] = torch.tensor(
                    [atoms.get_volume()], dtype=EnvPara.FLOAT_PRECISION
                )
            if "stress" not in atoms.info:
                try:
                    atoms.info["stress"] = atoms.get_stress()
                except:
                    pass
            if "stress" in atoms.info:
                stress = np.array(atoms.info["stress"])
                if stress.shape == (6,):
                    stress = np.array(
                        [
                            [stress[0], stress[5], stress[4]],
                            [stress[5], stress[1], stress[3]],
                            [stress[4], stress[3], stress[2]],
                        ]
                    )
                atoms.info["stress"] = stress
                if "virial" not in atoms.info and "virial" in properties:
                    atoms.info["virial"] = -atoms.get_volume() * stress
            if (
                "virial" in atoms.info
                and "stress" not in atoms.info
                and "stress" in properties
            ):
                atoms.info["stress"] = -atoms.info["virial"] / atoms.get_volume()

        padding_shape = {
            "site_energy": (len(atoms)),
            "energy": (1),
            "forces": (len(atoms), dim),
            "virial": (1, dim, dim),
            "stress": (1, dim, dim),
            "dipole": (1, dim),
            "polarizability": (1, dim, dim),
            "spin_torques": (len(atoms), dim),
            "magnetic_forces": (len(atoms), dim),
            "projected_fm": (len(atoms), dim),
            "direct_forces": (len(atoms), dim),
            "peratom_tensor": (len(atoms), dim, dim),
            "l3_tensor": (1, dim, dim, dim),
            "peratom_l3_tensor": (len(atoms), dim, dim, dim),
            'charge'      : (len(atoms)),
            'dipole_pme'  : (len(atoms), dim),
        }
        for key in properties:
            if key in atoms.info:
                value = atoms.info[key]
                if key == "energy" and ground_energy is not None:
                    value = (
                        np.asarray(value, dtype=np.float64)
                        - len(atoms) * ground_energy
                    )
                data[key + "_t"] = torch.tensor(
                    value, dtype=EnvPara.FLOAT_PRECISION
                ).reshape(padding_shape[key])
                if key + "weight" in atoms.info:
                    data[key + "_weight"] = torch.tensor(
                        atoms.info[key + "_weight"], dtype=EnvPara.FLOAT_PRECISION
                    ).reshape(padding_shape[key])
                else:
                    data[key + "_weight"] = torch.ones(
                        padding_shape[key], dtype=EnvPara.FLOAT_PRECISION
                    )
            else:
                data[key + "_t"] = torch.zeros(
                    padding_shape[key], dtype=EnvPara.FLOAT_PRECISION
                )
                data[key + "_weight"] = torch.zeros(
                    padding_shape[key], dtype=EnvPara.FLOAT_PRECISION
                )
        return data

    def __init__(
        self,
        indices: Optional[List[int]] = None,
        cutoff: float = 4.0,
        ground_energy: Optional[float] = None,
    ) -> None:
        self.indices = indices
        self.cutoff = cutoff
        self.ground_energy = ground_energy

    @abc.abstractmethod
    def __len__(self):
        pass

    @abc.abstractmethod
    def __getitem__(self, idx: int):
        pass

    def subset(self, indices: List[int]):
        ds = copy.copy(self)
        if ds.indices:
            ds.indices = [ds.indices[i] for i in indices]
        else:
            ds.indices = indices
        return ds


def atoms_collate_fn(batch):

    elem = batch[0]
    coll_batch = {}

    for key in elem:
        if key not in ["idx_i", "idx_j"]:
            coll_batch[key] = torch.cat([d[key] for d in batch], dim=0)

    # idx_i and idx_j should to be converted like
    # [0, 0, 1, 1] + [0, 0, 1, 2] -> [0, 0, 1, 1, 2, 2, 3, 4]
    for key in ["idx_i", "idx_j"]:
        coll_batch[key] = torch.cat(
            [
                batch[i][key] + torch.sum(coll_batch["n_atoms"][:i])
                for i in range(len(batch))
            ],
            dim=0,
        )

    coll_batch["batch"] = torch.repeat_interleave(
        torch.arange(len(batch)), repeats=coll_batch["n_atoms"].to(torch.long), dim=0
    )
    coll_batch["n_batch"] = torch.tensor(len(batch))
    coll_batch["n_dim"] = torch.tensor(elem["coordinate"].shape[1])
    return coll_batch


class MaxNodeSampler(Sampler):

    def __init__(self, sampler: Sampler[int], batch_size: int) -> None:

        self.sampler = sampler
        self.batch_size = batch_size
        self.node_num = [0] * len(self.sampler)
        for idx in self.sampler:
            self.node_num[idx] = self.sampler.data_source[idx]["n_atoms"]
        if max(self.node_num) > self.batch_size:
            raise Exception(
                f"Max atoms in one structure {max(self.node_num)} > batch_size {self.batch_size}"
            )

    def __iter__(self) -> Iterator[List[int]]:
        batch = []
        node_in_batch = 0
        for idx in self.sampler:
            if node_in_batch + self.node_num[idx] > self.batch_size:
                yield batch
                node_in_batch = 0
                batch = []
            node_in_batch += self.node_num[idx]
            batch.append(idx)
        if len(batch) > 0:
            yield batch


class MaxEdgeSampler(Sampler):

    def __init__(self, sampler: Sampler[int], batch_size: int) -> None:

        self.sampler = sampler
        self.batch_size = batch_size
        self.edge_num = [0] * len(self.sampler)
        for idx in self.sampler:
            self.edge_num[idx] = self.sampler.data_source[idx]["n_edges"]
        if max(self.edge_num) > self.batch_size:
            raise Exception(
                f"Max edge in one structure {max(self.edge_num)} > batch_size {self.batch_size}"
            )

    def __iter__(self) -> Iterator[List[int]]:
        batch = []
        edge_in_batch = 0
        for idx in self.sampler:
            if edge_in_batch + self.edge_num[idx] > self.batch_size:
                yield batch
                edge_in_batch = 0
                batch = []
            edge_in_batch += self.edge_num[idx]
            batch.append(idx)

        if len(batch) > 0:
            yield batch
