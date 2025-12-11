FROM nvcr.io/nvidia/tensorflow:20.03-tf1-py3

ENV DEBIAN_FRONTEND=noninteractive

# Install any extra system packages you need
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libsm6 \
    libxext6 \
    libxrender-dev && \
    rm -rf /var/lib/apt/lists/*

# Install additional Python packages
RUN pip install keras==2.2.4 opencv-python h5py imgaug

# Clone and install Mask R-CNN
RUN git clone https://github.com/matterport/Mask_RCNN.git /workspace/Mask_RCNN
WORKDIR /workspace/Mask_RCNN
RUN pip install .
