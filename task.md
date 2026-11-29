使用python环境：/root/data/devel/gh/FlashRT/.venv/bin/python

目标：将svdquant的w4a4算子使用tilelang进行实现，推理效率超过本项目中手写cutlass/cute风格的算子，只需要实现nvfp4版本，因为设备不支持int4的tensorcore计算，不要实现int4版本。
以下是可用的信息：
- tilelang源码目录：/root/data/devel/gh/tilelang
- /root/data/devel/gh/FlashQLA项目中tilelang算子实现
- /root/data/devel/gh/TileKernels项目中tilelang算子实现


只需要实现Jetson Thor设备上的最佳性能即可，需要针对设备信息进行autotune参数，其中设备信息如下：
- 1. blackwell架构，有关gemm算子实现时，务必使用tcgen05
- 2. Thor设备是端侧设备，SM数量只有20
- 3. Thor设备内存带宽较低，为273MiB/s，在算子优化或者算子融合时，一定要考虑带宽因素的影响
- 4. 仅需要在本机Jetson Thor T5000上实现性能最优
- 5. tilelang也支持cutedsl的backend, 不论哪种实现方式，目的为性能最优

将以上工作内容记录在文档中，包括优化动机，改进思路，具体实现，以及达到的成果。
