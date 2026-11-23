from benchmark_utils.cusz import CuSZ


class Solver(CuSZ):
    name = "cuSZ"
    pipeline = "lrz.."  # Lorenzo + default Huffman codec
