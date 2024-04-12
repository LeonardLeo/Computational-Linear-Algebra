# -*- coding: utf-8 -*-
"""
Measuring distance between vectors. 

Three functions are created for this project. The first function "distance_between_vectors" 
was created to be flexible in calculating row and column pair distance. 
To switch between choices, use the tanspose parameter. The function also allows 
to calculate the maximum and minimum distances when the parameters 
"return_max_distance_only" or "return_min_distance_only", are set to TRUE.
The other functions include saving the file to a specific location and labeling 
the dataframe with the genders of each patient.
"""

# Import Librares
import numpy as np
import pandas as pd

# Define relevant functions
def distance_between_vectors(matrix: np.array, 
                          filename: str = None, 
                          transpose: bool = False,
                          return_max_distance_only: bool = False,
                          return_min_distance_only: bool = False,
                          stop_row_j: int = None):
    # Store distances to create distance matrix
    distance_store = []
    # Store patient distances from one another
    patients_distances = []
    max_distance = 0
    min_distance = 1.0e+20
    patient_max_distance = None
    patient_min_distance = None
    
    store_max_distance = []
    store_min_distance = []

    patients_store = []
    # Transpose the matrix if needed where the columns become rows and rows become columns
    if transpose == True:
        matrix = np.transpose(matrix)
    for index, row_i in enumerate(matrix):
        store = []
        for index1, row_j in enumerate(matrix):
            if index == index1:
            # When distance is measured against the same vector return ZERO
                store.append(0)
            else:  
                # Collect infor on patients we are measuring and store it
                patients = (index, index1) 
                patients_store.append(patients)
                
                # STEP 1: Subtract row_j from row_i
                subtract_vectors = row_j - row_i
                # STEP 2:  Transpose the subtracted vector and multiply it by the subtracted vector
                # Same as ||x - Y|| = SQRT(DotProduct(Transpose(x - Y) and (x - Y)))
                distance = np.sqrt(np.transpose(subtract_vectors) @ subtract_vectors)
                distance = np.around(distance, 3)
                
                # Store values
                store.append(distance)
                patients_distances.append([patients, distance])
                # Check and update variables until the minimum and maximum distances have been obtained for each patient
                if distance > max_distance:
                    max_distance = distance
                    patient_max_distance = patients
                if distance < min_distance:
                    min_distance = distance
                    patient_min_distance = patients
        # Store distances
        distance_store.append(store)
        store_max_distance.append([patient_max_distance, max_distance])   
        store_min_distance.append([patient_min_distance, min_distance]) 
        # Initialize variables to default state
        max_distance = 0
        min_distance = 1.0e+20
        patient_max_distance = None
        patient_min_distance = None  
    # Create distance matrix array for all distances between each patient
    data = np.array(distance_store)
    if stop_row_j is not None:
        data = data[:stop_row_j, :stop_row_j]
    if return_max_distance_only == True:
        dataframe = pd.DataFrame(store_max_distance, columns = ["Patients", "Max_Distance"])
        # Save data
        dataframe.to_csv(f"generated_data/{filename}.csv", index = False) 
        return dataframe
    elif return_min_distance_only == True:
        dataframe = pd.DataFrame(store_min_distance, columns = ["Patients", "Min_Distance"])
        # Save data
        dataframe.to_csv(f"generated_data/{filename}.csv", index = False) 
        return dataframe
        
    # Save data
    if filename is not None:
        np.savetxt(fname = f"generated_data/{filename}.csv", X = data)
    return data

def get_first_patient_gender(row):
    row = row[0]
    gender = dataset.loc[row, "Gender"]
    return gender

def get_second_patient_gender(row):
    row = row[1]
    gender = dataset.loc[row, "Gender"]
    return gender

def get_gender_pairs(col):
    gender1 = col["First_Patient_Gender"]
    gender2 = col["Second_Patient_Gender"]
    
    if gender1 == -1 and gender2 == -1:
        return "Male to Male pair"
    if gender1 == 1 and gender2 == -1:
        return "Female to Male pair"
    if gender1 == -1 and gender2 == 1:
        return "Female to Male pair"
    if gender1 == 1 and gender2 == 1:
        return "Female to Female pair"

# Get Dataset
dataset = pd.read_csv("blood_p.csv")

# (A) Create and store a data matrix from the dataset
matrix_D = dataset.values
np.savetxt(fname = "generated_data/Matrix_D.csv", X = matrix_D)

# (B) Create a datamatrix without GENDER and store it
matrix_d = dataset.drop("Gender", axis = 1).values
np.savetxt(fname = "generated_data/Matrix_d_prime.csv", X = matrix_d)

# (C)
# Manually  
matrix_G = distance_between_vectors(matrix_d, filename = "Matrix_G")

# ---> (i) Print (in your code) the 5 × 5 sub-matrix G′ of G, where
# g′ij = gij for 1 ≤ i, j ≤ 5. Provide the matrix G′ in your pdf file.
matrix_g = distance_between_vectors(matrix_d, 
                                    filename = "Matrix_g_prime", 
                                    stop_row_j = 5)
print(matrix_g)

# ---> (ii) List all patients with max and min dC-distances from each other. 
matrixG_max_distance = distance_between_vectors(matrix_G, 
                                                filename = "Matrix_G_Maximum_Distance", 
                                                return_max_distance_only = True)
matrixG_min_distance = distance_between_vectors(matrix_G, 
                                                filename = "Matrix_G_Minimum_Distance", 
                                                return_min_distance_only = True)

# Gender analysis of maximum distances
gender_max_distance = matrixG_max_distance
gender_max_distance["First_Patient_Gender"] = gender_max_distance["Patients"].apply(get_first_patient_gender)
gender_max_distance["Second_Patient_Gender"] = gender_max_distance["Patients"].apply(get_second_patient_gender)
gender_max_distance["Gender_Pairwise_Distance"] = gender_max_distance.apply(get_gender_pairs, axis = 1)
view_categories = gender_max_distance["Gender_Pairwise_Distance"].value_counts()

# Gender analysis of minimum distances
gender_min_distance = matrixG_min_distance
gender_min_distance["First_Patient_Gender"] = gender_min_distance["Patients"].apply(get_first_patient_gender)
gender_min_distance["Second_Patient_Gender"] = gender_min_distance["Patients"].apply(get_second_patient_gender)
gender_min_distance["Gender_Pairwise_Distance"] = gender_min_distance.apply(get_gender_pairs, axis = 1)
view_categories1 = gender_min_distance["Gender_Pairwise_Distance"].value_counts()

# (D) 
matrix_H = distance_between_vectors(matrix_G, filename = "Matrix_H")

# ---> List all patients with max and min dC-distances from each other. 
matrixH_max_distance = distance_between_vectors(matrix_H, 
                                                filename = "Matrix_H_Maximum_Distance", 
                                                return_max_distance_only = True)
matrixH_min_distance = distance_between_vectors(matrix_H, 
                                                filename = "Matrix_H_Minimum_Distance", 
                                                return_min_distance_only = True)

# Gender analysis of maximum distances
max_distance_gender = matrixH_max_distance
max_distance_gender["First_Patient_Gender"] = max_distance_gender["Patients"].apply(get_first_patient_gender)
max_distance_gender["Second_Patient_Gender"] = max_distance_gender["Patients"].apply(get_second_patient_gender)
max_distance_gender["Gender_Pairwise_Distance"] = max_distance_gender.apply(get_gender_pairs, axis = 1)
view_categories2 = max_distance_gender["Gender_Pairwise_Distance"].value_counts()

# Gender analysis of minimum distances
min_distance_gender = matrixH_min_distance
min_distance_gender["First_Patient_Gender"] = min_distance_gender["Patients"].apply(get_first_patient_gender)
min_distance_gender["Second_Patient_Gender"] = min_distance_gender["Patients"].apply(get_second_patient_gender)
min_distance_gender["Gender_Pairwise_Distance"] = min_distance_gender.apply(get_gender_pairs, axis = 1)
view_categories3 = gender_min_distance["Gender_Pairwise_Distance"].value_counts()
