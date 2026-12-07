/*
* -----------Anamaria Carla Grigoroiu--------------
* -----------Student Computer Sience, University of Plymouth, UK-----------------
* -----------PArralael Programming with CUDA C/C++-----------------
* -----------COMP3001---------------
*/

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

int compare (const int* a, const int* b, const int*c),

#define VECTOR_LENGHT 100000 //input size

#define MAC_NUMBER_OF_BLOCKS 65535



__GLOBAL__void addWithBlocks(int* a, int* b, int* c) {
	if(blockIdx.x <VECTOR_LENGHT) {
		c[blockIdx.x] = a[blockIdx.x] + b[blockIdx.x];
	}
}

int main() {}