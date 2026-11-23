from benchmark_utils.cusz import CuSZ


class Solver(CuSZ):
    name = "cuSZ-Hi"
    pipeline = "preset:hicr"  # spline + Huffman + LC lossless pass
    f32_only = True
