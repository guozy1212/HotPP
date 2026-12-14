# **HotPP: High order tensor Passing Potential**
[![Documentation Status](https://readthedocs.org/projects/hotpp/badge/?version=latest)](https://hotpp.readthedocs.io/en/latest/?badge=latest)

# Introduction
`HotPP` is an open-source package designed for constructing message passing network interatomic potentials. It facilitates the utilization of arbitrary order Cartesian tensors as messages while maintaining equivalence maintenance.

# Current Features
* Building machine learning potentials for molecular and periodic systems;
* Learning dipole moments and polarizability tensors;
* Interface to LAMMPS and ASE;


# Documentation
* An overview of code documentation and tutorials for getting started with `HotPP` can be found [here](https://hotpp.readthedocs.io/en/latest/) folder.
* Optional inference acceleration, tensor readouts, benchmarks, and merge review: [开发报告](docs/INFERENCE_DEVELOPMENT_REPORT_CN.md).
* HotPP Flash · [快速上手](docs/FLASH_QUICKSTART_CN.md) · [融合推理与参数](docs/FUSED_INFERENCE_CN.md). `backend="flash"` and `backend="fused"` use the same kernels and defaults.
* Native CUDA · [快速上手与自动编译](docs/NATIVE_CUDA_QUICKSTART_CN.md) · [原生引擎与独立部署](docs/NATIVE_CUDA_CN.md). Use `backend="native_cuda"` for compatible short-range models.
* Ewald/PME long-range interactions and compatibility with fast inference: [长程合并说明](docs/LONG_RANGE_MERGE_CN.md).
* One-layer DPA4C-style readout with accelerated Ewald/PME inference: [长程推理加速](docs/LONG_RANGE_ACCELERATION_CN.md).
* GPU training with forces and virials: [Flash 训练](docs/TRAINING_FLASH_CN.md) · [动态批次与 PME 编译](docs/TRAINING_ACCELERATION_CN.md).
* Acceleration coverage and release validation for the `fast` branch: [发布核对](docs/FAST_BRANCH_AUDIT_CN.md).

# Installation
<span id= "using_pip"> </span>

## hotpp-fast: Linux GPU installation with uv

From the repository root, use Python 3.12 and the validated CUDA 12.8 stack:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
source .venv/bin/activate
uv pip check
hotpp -v
```

`requirements.txt` includes training, inference, CLI, and regression-test
dependencies. `uv.toml` selects the CUDA 12.8 PyTorch index; Triton and CUDA
runtime libraries are resolved automatically. System requirements, compilation
caches, and offline installation are described in
[集群安装说明（uv）](docs/CLUSTER_INSTALL_UV_CN.md).

## Use pip 
You can use https:
```shell
$ pip install git+https://gitlab.com/bigd4/hotpp.git
```
or use [ssh](https://docs.gitlab.com/ee/user/ssh.html)
```shell
$ pip install git+ssh://git@gitlab.com/bigd4/hotpp.git
```
Your may need to add `--user` if you do not have the root permission. Or use `--force-reinstall` if you already  have `HotPP` (add `--no-dependencies` if you do not want to reinstall the dependencies).


## From Source
1. Use git clone to get the source code:
```shell
$ git clone https://gitlab.com/bigd4/hotpp.git
```
Alternatively, you can download the source code from website.

2. Go into the directory and install with pip:
```shell
$ pip install -e .
```
pip will read **setup.py** in your current directory and install. The `-e` option means python will directly import the module from the current path, but not copy the codes to the default lib path and import the module there, which is convenient for modifying in the future. If you do not have the need, you can remove the option.
<!-- 
## Offline package

We provide an offline package in the [release](https://gitlab.com/bigd4/magus/-/releases). You can also use [conda-build](https://docs.conda.io/projects/conda-build/en/latest/) and [constructor](https://conda.github.io/constructor/) to make it by yourself as described [here](https://gitlab.com/bigd4/magus/-/tree/master/conda).  
After get the package,
```shell
$ chmod +x magus-***-Linux-x86_64.sh
$ ./magus-***-Linux-x86_64.sh
```
and follow the guide. -->
## Check
You can use 
```shell
$ hotpp -v
```
to check if you have installed successfully

## Update
If you installed by pip, use:
```shell
$ hotpp update
```
If you installed from source, use:
```shell
$ cd <path-to-magus-package>
$ git pull origin master
```
<!-- 
# Environment variables
## Job management system
Add
```shell
$ export JOB_SYSTEM=LSF/SLURM/PBS
```
in your `~/.bashrc` according to your job management system (choose one of them).  

## Auto completion
Put [`auto_complete.sh`](https://gitlab.com/bigd4/magus/-/blob/master/magus/auto_complete.sh) in your `PATH` like:
```shell
source <your-path-to>/auto_complete.sh
``` -->

# Interface
Optional training acceleration and measured PME results are documented in
[训练加速报告](docs/TRAINING_ACCELERATION_CN.md), with a
[complete PME configuration](benchmarks/training_fast_20260911/best_pme_input.yaml).

`HotPP` now support [ASE](https://wiki.fysik.dtu.dk/ase/ase/calculators/calculators.html#module-ase.calculators) and [lammps](https://www.lammps.org/). 
## ASE
## LAMMPS

# Contributors
HotPP is developed by Prof. Jian Sun's group (https://sun.nju.edu.cn) at the School of Physics at Nanjing University.

The contributors are:
- Jian Sun
- Junjie Wang
- Yong Wang
- Haoting Zhang
- Ziyang Yang
- Zhixin Liang
- Jiuyang Shi

# Citations
| Reference | cite for what                         |
| --------- | ------------------------------------- |
| [1]    | for any work that used `HotPP`        |


# Reference

[1] 1. Wang, J. et al. E(n)-Equivariant cartesian tensor message passing interatomic potential. Nat Commun 15, 7607 (2024). https://doi.org/10.1038/s41467-024-51886-6
