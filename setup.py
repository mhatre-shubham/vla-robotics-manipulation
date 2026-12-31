from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="vla-robotics-manipulation",
    version="0.1.0",
    description="Vision-Language-Action models for robotic manipulation using SmolVLA",
    long_description=long_description,
    long_description_content_type="text/markdown",

    packages=find_packages(),

    python_requires=">=3.10",
    include_package_data=True,
    zip_safe=False,
)