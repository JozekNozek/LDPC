import math
from typing import List
import random
import numpy as np
from ldpcDecode import *
import sympy as sp

# =======================================================
# 23-bit Pseudo-Random Binary Sequence Generator (PRBS23)
# =======================================================
def prbs23(start):
    '''Implements a standard 23-bit pseudo-random sequence generator.
    Produces a sequence with a period of 2^23 - 1.
    This is used to generate random-like numbers deterministically.'''
    x = start
    b0 = x & 1              # Bit 0
    b1 = int((x & 32) / 32) # Bit 5 (bit index 5 = 2^5 = 32)
    x = (x >> 1) | ((b0 ^ b1) << 22)  # Shift right, inject XOR result into bit 22
    return x

# =========================
# LDPC Matrix Row Generator
# =========================
def matrix_line(N, M, fec_algo_version=1):
    '''Generates line N of an MxM parity check matrix for LDPC encoding.
    
    Args:
        N (int): Line number (0-based).
        M (int): Matrix dimension (number of fragments).
        fec_algo_version (int): Either 1 (sparser, faster) or 2 (denser, more redundant).
    
    Returns:
        list: A binary list of length M with ~M/2 ones.
    '''

    nb_coeff = 0          # Number of coefficients (i.e., 1's) added so far
    line = [0] * M        # Initialize row as all zeros

    # Determine if M is a power of two (affects randomness)
    pow2 = 1 if (M & (M - 1) == 0) and M != 0 else 0

    # Seed the PRBS differently for each row
    x = 1 + (1001 * (N + 1))

    # Goal: Fill this line with ~M/2 randomly placed 1s
    while ((fec_algo_version == 2 and line.count(1) < math.floor(M / 2)) or
           (fec_algo_version == 1 and nb_coeff < math.floor(M / 2))):

        r = M + pow2  # Max range for PRBS modulus

        # PRBS loop to ensure we get a number in the range [0, M-1]
        while r >= M:
            x = prbs23(x)     # Generate next pseudo-random number
            r = x % (M + pow2)

        # Only set bits that aren't already set to avoid duplicates
        if line[r] == 0:
            line[r] = 1
            nb_coeff += 1     # Only count new coefficients

    
    # print(f"MATRIX LINE {N}:  {' '.join(str(v) for v in line)}")

    return line

def generate_coded_fragments(
    data: bytearray,
    fragment_size: int,
    redundancy: int
):
    
    original_size = len(data)
    remainder = original_size % fragment_size
    padding_size = (fragment_size - remainder) if remainder != 0 else 0

    # Pad the binary data if needed
    if padding_size > 0:
        firmware_data += bytes([0] * padding_size)

    # Split into fragments
    uncoded_fragments = [
        data[i:i + fragment_size]
        for i in range(0, len(data), fragment_size)
    ]

    M = len(uncoded_fragments)
    coded_fragments = []
    matrix = []

    # Generate LDPC-coded fragments
    for y in range(redundancy):
        matrix_row = matrix_line(y, M)
        matrix.append(matrix_row)
        coded = bytearray(fragment_size)

        for x, bit in enumerate(matrix_row):
            # print(f"BEFORE ENCODING msg{x}:  {' '.join(f'{b:02X}' for b in coded)}")
            if bit == 1:
                for i in range(fragment_size):
                    coded[i] ^= uncoded_fragments[x][i]
            # print(f"AFTER ENCODING msg{x}:  {' '.join(f'{b:02X}' for b in coded)}")

        coded_fragments.append(bytes(coded))

    return uncoded_fragments, coded_fragments, padding_size, matrix

def generate_random_bytearray(length: int) -> bytearray:
    """Generate a bytearray with random byte values."""
    return bytearray(random.randint(0, 255) for _ in range(length))

if __name__ == "__main__":
    # Main execution code
    numOfBytesTotalInfo = 50
    numOfFragments = 15
    codedMsgLenBytes = 5

    rawPayload = generate_random_bytearray(numOfBytesTotalInfo)
    uncodedFragments, codedFragments, paddingSize, matrix = generate_coded_fragments(rawPayload, codedMsgLenBytes, numOfFragments)

    # print("H MATRIX?:")
    # for i in range(numOfFragments):
    #     if (i + 1) <= 9:
    #         print(f"{i + 1}:    {matrix[i]}")
    #     elif (i + 1) >= 10:
    #         print(f"{i + 1}:   {matrix[i]}")
    #     elif (i + 1) >= 100:
    #         print(f"{i + 1}:  {matrix[i]}")
    #     elif (i + 1) >= 1000:
    #         print(f"{i + 1}: {matrix[i]}")

    print("")
    print("")

    print(f"UNCODED FRAGMENTS [length: {len(uncodedFragments)}]:")
    for i in range(len(uncodedFragments)):
        if (i + 1) <= 9:
            print(f"{i + 1}:    {' '.join(f'{b:02X}' for b in uncodedFragments[i])}")
        elif (i + 1) >= 10:
            print(f"{i + 1}:   {' '.join(f'{b:02X}' for b in uncodedFragments[i])}")
        elif (i + 1) >= 100:
            print(f"{i + 1}:  {' '.join(f'{b:02X}' for b in uncodedFragments[i])}")

    print("")
    print("")

    print(f"CODED FRAGMENTS [length: {len(codedFragments)}]:")
    for i in range(len(codedFragments)):
        if (i + 1) <= 9:
            print(f"{i + 1}:    {' '.join(f'{b:02X}' for b in codedFragments[i])}")
        elif (i + 1) >= 10:
            print(f"{i + 1}:   {' '.join(f'{b:02X}' for b in codedFragments[i])}")
        elif (i + 1) >= 100:
            print(f"{i + 1}:  {' '.join(f'{b:02X}' for b in codedFragments[i])}")

    print("")
    print("")
    print(f"And finally padding size: {paddingSize}, now let's try numpy array method...")

    codedFragments_np = np.array([np.frombuffer(frag, dtype=np.uint8) for frag in codedFragments], dtype=object)
    uncodedFragments_np = np.array([np.frombuffer(frag, dtype=np.uint8) for frag in uncodedFragments], dtype=object)

    G_matrix = np.array(matrix, dtype=int)
    G_matrix = G_matrix.T
    print("############################################################")
    print("")
    print("GENERATOR MATRIX:")
    print("")
    print(G_matrix)
    print("")
    print("############################################################")

    G_matrix_rref = rref_binary(G_matrix)
    print("############################################################")
    print("")
    print("GENERATOR MATRIX RREF:")
    print("")
    print(G_matrix_rref)
    print("")
    print("############################################################")

    G_T_matrix_rref = rref_binary(G_matrix.T)
    print("############################################################")
    print("")
    print("GENERATOR MATRIX TRANSPONED RREF:")
    print("")
    print(G_T_matrix_rref)
    print("")
    print("############################################################")

    # Convert to SymPy and work in GF(2)
    # G_sympy = sp.Matrix(G_matrix)

    # # Get RREF in GF(2)
    # G_rref, pivot_cols = G_sympy.rref()
    # G_rref_binary = np.array(G_rref, dtype=int) % 2

    G_rref_binary = G_matrix_rref

    k = G_rref_binary.shape[0]  # Number of rows (information bits)
    n = G_rref_binary.shape[1]  # Number of columns (code length)

    print(f"k = {k}, n = {n}")

    # Extract P from G = [I_k | P]
    # The first k columns should be identity (pivot columns)
    P = G_rref_binary[:, k:]  # P is k x (n-k)

    # Construct H = [P^T | I_{n-k}] in GF(2)
    I_n_minus_k = np.eye(n - k, dtype=int)
    H = np.hstack([P.T, I_n_minus_k]) % 2  # Apply mod 2

    print("H MATRIX (in GF(2)):")
    print(H)

    # Verify: GH^T should equal 0 (mod 2)
    result = (G_rref_binary @ H.T) % 2
    print("\nVerification (GH^T mod 2):")
    print(result)
    print("Valid:", np.allclose(result, 0))

    print("VALID2:", checkCodedMessagesParity(H, codedFragments_np))

    recover_ldpc_messages(H, codedFragments_np, [0, 1, 3, 5])

    decodeMessagesLdpc(G_matrix.T, codedFragments_np)

    print("############################################################")
    print("")
    print("UNCODED FRAGMENTS GENERATED AT THE BEGGINING:")
    print("")
    print(uncodedFragments_np)
    print("")
    print("############################################################")