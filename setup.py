from setuptools import setup, find_packages
from hotpp import __version__


with open('README.md', encoding='utf-8') as f:
    long_description = f.read()


setup(
    name="miaonet",
    version=__version__,
    author="Wang Junjie",
    author_email="141120108@smail.nju.edu.cn",
    url="https://git.nju.edu.cn/bigd4/tpn",
    packages=find_packages(),
    package_data={"hotpp.native_cuda": ["*.cu", "*.cuh", "*.h", "*.cpp", "CMakeLists.txt"]},
    python_requires=">=3.8",
    install_requires=[
        "numpy",     
        "ase",
        "pyyaml",
        "torch",
        "pytorch-lightning",
        "tensorboard",
        "tensorboardX",
        "scipy",
        "matplotlib",
        "tqdm",
    ],
    license="MIT",
    description="MiaoNet: Moment tensor InterAggregate Operation Net",
    long_description=long_description,
    long_description_content_type="text/markdown",
    entry_points={"console_scripts": ["hotpp = hotpp.entrypoints.main:main"]},
)
