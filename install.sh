#!/bin/bash
# =====================================================================================
# Installation script for setting up the required Conda environment.
#
# This script creates a new Conda environment named 'skg_cd' with Python 3.12
# and installs all necessary dependencies, including PyTorch, PyTorch Geometric,
# and other specified packages from requirements.txt and other sources.
# =====================================================================================

echo "Setting up the skg_cd environment..."

# Create the Conda environment
conda create -n skg_cd python=3.12 -y

# Activate the environment
# Note: 'conda activate' might not work in non-interactive scripts.
# Depending on your shell configuration, you might need to run this manually
# or source this script.
source activate skg_cd

# Install PyTorch and related packages for CUDA 11.8
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric dependencies, compatible with PyTorch 2.2.0 and CUDA 11.8
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.2.0+cu118.html

# Install PyTorch Geometric
pip install torch_geometric

# Install other PyPI packages using the Tsinghua mirror for faster downloads in China.
# If you are outside China, you can remove the '-i' flag.
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple accelerate==0.25.0 alembic==1.14.0 databricks-sdk==0.37.0 docker==7.1.0 einops==0.8.0 geopandas==1.0.1 google-auth==2.36.0 graphene==3.4.3 huggingface-hub==0.29.3 mako==1.3.6 mlflow==2.17.2 pyogrio==0.9.0 pyproj==3.7.1 requests==2.32.3 shapely==2.0.7 tokenizers==0.15.2 transformers==4.35.2 waitress==3.0.0 setproctitle attrs==25.3.0 branca==0.8.1 brotli==1.1.1 certifi==2024.7.4 cffi==1.17.1 charset-normalizer==3.4.1 click==8.1.8 click-plugins==1.1.1 cligj==0.7.2 colorama==0.4.6 contourpy==1.1.1 cycler==0.12.1 cykhash==2.0.1 cython==3.0.11 folium==0.18.0 fonttools==4.57.0 geographiclib==2.0 geopy==2.4.1 h2==4.1.0 hpack==4.0.0 hyperframe==6.0.1 idna==3.10 importlib-metadata==8.5.0 importlib-resources==6.4.5 jinja2==3.1.6 joblib==1.4.2 kiwisolver==1.4.7 leuvenmapmatching==1.1.4 lxml==5.3.1 mapclassify==2.6.0 markupsafe==3.0.2 matplotlib==3.9.4 munkres==1.1.4 networkx==3.2.1 numpy==1.26.4 osmium==4.0.2 packaging==24.2 pandas==2.2.3 pillow==11.1.0 pyparsing==3.2.3 pyqt5==5.15.11 pyqt5-sip==12.17.0 pyrobuf==0.9.3 pyrosm==0.6.2 pyshp==2.3.1 pysocks==1.7.1 python-dateutil==2.9.0.post0 python-rapidjson==1.20 pytz==2024.1 rtree==1.4.0 scikit-learn==1.6.1 scipy==1.13.1 six==1.17.0 smopy==0.0.8 sumolib==1.22.0 tensorly==0.9.0 threadpoolctl==3.6.0 urllib3==2.3.0 win_inet_pton==1.1.0 xlwt==1.3.0 xyzservices==2024.9.0 zipp==3.21.0 zstandard==0.23.0

echo "Environment setup complete!"
echo "To activate the environment, run: conda activate skg_cd"