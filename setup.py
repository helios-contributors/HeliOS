"""
Setup script for Nexus satellite constellation simulator.
"""

from setuptools import setup, find_packages

with open("README_NEW.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="nexus-satellite-sim",
    version="0.1.0",
    author="Nexus Team",
    description="Market-driven autonomy for satellite edge computing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/nexus",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Astronomy",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.14.0",
        "skyfield>=1.45",
        "sgp4>=2.21",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "joblib>=1.2.0",
        "h5py>=3.8.0",
        "networkx>=3.1",
        "pytest>=7.3.0",
        "pytest-cov>=4.1.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "ipykernel>=6.23.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
)
