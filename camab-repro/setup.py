from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="llmexp",
    version="0.1.0",
    description="CAMAB: Context Attribution with Multi-Armed Bandit Optimization (ACL 2026 Findings).",
    author="Deng Pan",
    url="https://github.com/pd90506/camab",
    license="MIT",
    packages=find_packages(exclude=["scripts", "scripts.*", "notebooks", "output"]),
    install_requires=requirements,
    python_requires=">=3.9",
)
