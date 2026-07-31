# Edit the file to change the package requirements
# Command to build :  docker build -t object_detection .

# FROM nvcr.io/nvidia/cuda:10.0-cudnn7-devel-ubuntu18.04
# FROM nvcr.io/nvidia/cuda:10.2-cudnn8-devel-ubuntu18.04
FROM nvcr.io/nvidia/pytorch:25.03-py3

ENV cwd="/home/"
WORKDIR $cwd

ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8
ENV TZ=Asia/Singapore
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

RUN apt-get -y update
RUN apt-get -y upgrade
RUN apt -y update

RUN apt-get install -y \
    python3-tk
#     software-properties-common \
#     build-essential \
#     checkinstall \
#     cmake \
#     pkg-config \
#     yasm \
#     git \
#     vim \
#     curl \
#     wget \
#     sudo \
#     apt-transport-https \
#     libcanberra-gtk-module \
#     libcanberra-gtk3-module \
#     dbus-x11 \
#     vlc \
#     iputils-ping \
#     python3-dev \
#     python3-pip


RUN apt-get clean && rm -rf /tmp/* /var/tmp/* /var/lib/apt/lists/* && apt-get -y autoremove

RUN rm -rf /var/cache/apt/archives/

### APT END ###

# RUN /usr/bin/python3 -m pip install --upgrade pip
RUN python3 -m pip install --upgrade pip setuptools

COPY requirements.txt requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt
