from setuptools import setup,find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="morphotriad",
    version="0.1.0",
    author="shubh-2006",
    packages=find_packages(),
    install_requires = requirements,
)