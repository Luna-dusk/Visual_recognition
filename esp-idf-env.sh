#!/bin/bash
# ESP-IDF 5.4 environment for this project; source this file in Bash.
export IDF_PATH=/home/violet/esp/esp-idf
export IDF_TOOLS_PATH=/home/violet/.espressif
export IDF_PYTHON_ENV_PATH=/home/violet/.espressif/python_env/idf5.4_py3.10_env
export IDF_TARGET=esp32s3
export PATH="$IDF_PYTHON_ENV_PATH/bin:/usr/bin:/bin:$PATH"
source "$IDF_PATH/export.sh"
