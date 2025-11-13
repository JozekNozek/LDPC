import numpy as np



def hex_to_bits(hex_string):
    bytes_list = [int(x, 16) for x in hex_string.split()]
    bits = []
    for byte in bytes_list:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return np.array(bits, dtype=np.uint8)

def bits_to_hex(bits):
    hex_list = []
    for i in range(0, len(bits), 8):
        byte_val = sum(bit << (7-j) for j, bit in enumerate(bits[i:i+8]))
        hex_list.append(f"{byte_val:02X}")
    return " ".join(hex_list)




def gaussian_elimination_gf2(A, b):

    #######################################
    # A = np.array([[2, 1],
    #           [1, 3]])
    # b = np.array([5, 6])

    # Ab = np.hstack([A, b.reshape(-1, 1)])
    # print(Ab)
    # Output:
    # [[2 1 5]
    #  [1 3 6]]

    A = A.copy().astype(int)
    b = b.copy().astype(int)
    m, n = A.shape
    
    # Augmented matrix [A | b]
    Ab = np.hstack([A, b.reshape(-1, 1)])
    
    #######################################

    print("#####################################################")
    print("Ab BEFORE LOOP:")
    print(Ab)
    print("#####################################################")

    # Forward elimination
    pivot_row = 0
    for col in range(n):
        # Find pivot
        for row in range(pivot_row, m):
            if Ab[row, col] == 1:
                Ab[[pivot_row, row]] = Ab[[row, pivot_row]]
                break
            else:
                continue
        
        # Eliminate using XOR
        for row in range(m):
            if row != pivot_row and Ab[row, col] == 1:
                Ab[row] = (Ab[row] + Ab[pivot_row]) % 2
        
        pivot_row += 1

        print(f"Ab after iteration {col}, pivot row: {pivot_row}")
        print("\r\n")
        print(Ab)
        print("#####################################################")

    
    # Extract solution
    x = np.zeros(n, dtype=int)
    for i in range(min(pivot_row, n)):
        x[i] = Ab[i, -1]

    print("#####################################################")
    print("SOLUTION:")
    print("\r\n")
    print(x)
    
    return x





def recover_ldpc_messages(H, coded_messages, missing_ids):
    fragmentNum, fragmentLen = coded_messages.shape
    m, n = H.shape
    # Build equations for this bit position
    equations = []
    rhs = []
        
    for row in range(len(missing_ids)):
        h_row = H[row]
        
        # Coefficients for unknowns
        coeffs = [h_row[i] for i in missing_ids]
        
        # Right-hand side: XOR of known bits
        rhs_val = [0] * fragmentLen
        for msg_id in range(fragmentNum):
            if msg_id not in missing_ids and h_row[msg_id] == 1:
                rhs_val ^= coded_messages[msg_id]
        
        equations.append(coeffs)
        rhs.append(rhs_val)
    
    # Solve system
    A = np.array(equations)
    b = np.array(rhs)
    
    print("############################################")
    print("")
    print("EQUATIONS:")
    print("")
    print(A)
    print("")
    print("############################################")


    print("############################################")
    print("")
    print("SOLUTIONS before rref:")
    print("")
    print(b)
    print("")
    print("############################################")

    print("############################################")
    print("")
    print("EQUATIONS RREF:")
    print("")
    print(rref_binary(A))
    print("")
    print("############################################")

    solution, discard = gaussian_elimination(A, b)
    print("############################################")
    print("")
    print("SOLUTIONS AFTER RREF:")
    print("")
    print(solution)
    print("")
    print("############################################")


def rref_binary(matrix):
    """
    Compute the Reduced Row Echelon Form (RREF) of a binary matrix (elements are 0 or 1).
    Uses only row swapping and XOR operations (no built-in functions).
    
    Parameters:
    -----------
    matrix : np.array
        Input binary matrix with elements 0 or 1
        
    Returns:
    --------
    np.array
        Matrix in reduced row echelon form
    """
    # Create a copy to avoid modifying the original matrix
    A = matrix.copy()
    rows, cols = A.shape
    
    current_row = 0
    
    # Forward phase: Create row echelon form
    for col in range(cols):
        # Find pivot (non-zero entry in current column at or below current_row)
        pivot_row = None
        for row in range(current_row, rows):
            if A[row, col] == 1:
                pivot_row = row
                break
        
        # If no pivot found in this column, move to next column
        # A non zero entry should be found in each column so this code never executes?
        if pivot_row is None:
            # print("")
            # print("")
            # print("")
            # print("")
            # print("THIS SHIT HAPPENS!!!")
            # print("")
            # print("")
            # print("")
            # print("")
            continue
        
        # Swap rows if needed to bring pivot to current_row position
        if pivot_row != current_row:
            A[[current_row, pivot_row]] = A[[pivot_row, current_row]]
        
        # Eliminate all entries below the pivot using XOR
        for row in range(current_row + 1, rows):
            if A[row, col] == 1:
                # XOR the current row with the pivot row
                A[row] = A[row] ^ A[current_row]
        
        current_row += 1
        
        # If we've processed all rows, exit early
        if current_row >= rows:
            break
    
    # Backward phase: Create reduced row echelon form
    # Work from bottom to top to eliminate entries above pivots
    for row in range(rows):
        # Find the pivot column for this row (leftmost 1)
        pivot_col = None
        for col in range(cols):
            if A[row, col] == 1:
                pivot_col = col
                break
        
        # If this row is all zeros, skip it
        # A non zero entry should be found in each column so this code never executes?
        if pivot_col is None:
            print("")
            print("")
            print("")
            print("")
            print("THIS SHIT HAPPENS!!!")
            print("")
            print("")
            print("")
            print("")
            continue
        
        # Eliminate all entries above the pivot using XOR
        for r in range(row):
            if A[r, pivot_col] == 1:
                # XOR row r with the current row
                A[r] = A[r] ^ A[row]
    
    return A


def checkCodedMessagesParity(H: np.array, messages: np.array) -> bool:
    m, n = H.shape
    numberOfFragments, fragmentLen = messages.shape
    result = []
    for row in range(m):
        xorOperation = [0] * fragmentLen
        for col in range(n):
            if H[row][col] == 1:
                xorOperation ^= messages[col]
        
        result.append(xorOperation)

    result = np.array(result, dtype = int)
    
    return np.allclose(result, 0)



def gaussian_elimination(equationsMatrix, rightHandSolutions):
    """
    Compute the Reduced Row Echelon Form (RREF) of a binary matrix (elements are 0 or 1).
    Uses only row swapping and XOR operations (no built-in functions).
    
    Parameters:
    -----------
    matrix : np.array
        Input binary matrix with elements 0 or 1
        
    Returns:
    --------
    np.array
        Matrix in reduced row echelon form
    """
    # Create a copy to avoid modifying the original matrix
    A = equationsMatrix.copy()
    rows, cols = A.shape
    
    rhs = rightHandSolutions.copy()

    current_row = 0
    
    # Forward phase: Create row echelon form
    for col in range(cols):
        # Find pivot (non-zero entry in current column at or below current_row)
        pivot_row = None
        for row in range(current_row, rows):
            if A[row, col] == 1:
                pivot_row = row
                break
        
        # If no pivot found in this column, move to next column
        # A non zero entry should be found in each column so this code never executes?
        if pivot_row is None:
            print("")
            print("")
            print("")
            print("")
            print("THIS SHIT HAPPENS!!!")
            print("")
            print("")
            print("")
            print("")
            continue
        
        # Swap rows if needed to bring pivot to current_row position
        if pivot_row != current_row:
            A[[current_row, pivot_row]] = A[[pivot_row, current_row]]
            rhs[[current_row, pivot_row]] = rhs[[pivot_row, current_row]]
        
        # Eliminate all entries below the pivot using XOR
        for row in range(current_row + 1, rows):
            if A[row, col] == 1:
                # XOR the current row with the pivot row
                A[row] = A[row] ^ A[current_row]
                rhs[row] = rhs[row] ^ rhs[current_row]
        
        current_row += 1
        
        # If we've processed all rows, exit early
        if current_row >= rows:
            break
    
    # Backward phase: Create reduced row echelon form
    # Work from bottom to top to eliminate entries above pivots
    for row in range(rows):
        # Find the pivot column for this row (leftmost 1)
        pivot_col = None
        for col in range(cols):
            if A[row, col] == 1:
                pivot_col = col
                break
        
        # If this row is all zeros, skip it
        # A non zero entry should be found in each column so this code never executes?
        if pivot_col is None:
            continue
        
        # Eliminate all entries above the pivot using XOR
        for r in range(row):
            if A[r, pivot_col] == 1:
                # XOR row r with the current row
                A[r] = A[r] ^ A[row]
                rhs[r] = rhs[r] ^ rhs[row]
    
    return rhs, A

def decodeMessagesLdpc(generator_t, coded_messages):
    decoded, GT_rref = gaussian_elimination(generator_t, coded_messages)
    print("############################################")
    print("")
    print("DECODED MESSAGES:")
    print("")
    print(decoded)
    print("")
    print("############################################") 