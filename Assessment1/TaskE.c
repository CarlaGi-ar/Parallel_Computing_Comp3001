/*
------------------DR VASILIOS KELEFOURAS-----------------------------------------------------
------------------COMP3001 ------------------------------------------------------------------
------------------PARALLEL PROGAMMING MODULE-------------------------------------------------
------------------UNIVERSITY OF PLYMOUTH, SCHOOL OF ENGINEERING, COMPUTING AND MATHEMATICS---
*/

/*
THIS IS AN IMPLEMENTATION OF A SIMPLE CNN MODEL USING 17 LAYERS. 
COMPILE USING gcc cnn_26_27.c -o p -O3 -fopenmp
*/

//CNN architecture with 17 layers is as follows:
//LAYER #1 - conv2d [batch, 128, 128, 3, 2, 2, 5, 5, 64]
//LAYER #2 - ReLU 	[batch, 62, 62, 64]
//LAYER #3 - pooling 2,2 [batch, 64, 31, 31]
//LAYER #4 - conv2d [batch, 31, 31, 64, 1, 1, 3, 3, 128]
//LAYER #5 - ReLU
//LAYER #6 - pooling 2,2 [batch, 128, 14, 14]
//LAYER #7 - conv2d [batch, 14, 14, 128, 1, 1, 3, 3, 256]
//LAYER #8 - ReLU
//LAYER #9 - conv2d [batch, 12, 12, 256, 1, 1, 3, 3, 256]
//LAYER #10 - ReLU
//LAYER #11 - conv2d [batch, 10, 10, 256, 1, 1, 3, 3, 512]
//LAYER #12 - ReLU
//LAYER #13 - pooling 2,2 [batch, 512, 4, 4]
//LAYER #14 - flatten [batch, 512 * 4 * 4 = 8192]
//LAYER #15 - Fully Connected [batch,8192,4096]
//LAYER #16 - 2d ReLU [batch, 4096]
//LAYER #17 - Fully Connected [batch, 4096,10]


#include <stdio.h>
#include <float.h> 
#include <omp.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>  // AVX and FMA intrinsics


float * tensor1; //pointer to tensor
float * tensor2; //pointer to tensor 
float * tensor3; //pointer to tensor 
float * tensor4; //pointer to tensor 
float * tensor5; //pointer to tensor 
float * tensor6; //pointer to tensor 
float * tensor7; //pointer to tensor 
float * tensor8; //pointer to tensor 
float * tensor9; //pointer to tensor 
float * tensor10; //pointer to tensor 
float * tensor11; //pointer to tensor 
float * filter1; //pointer to filter array
float * filter2; //pointer to filter array
float * filter3; //pointer to filter array
float * filter4; //pointer to filter array
float * filter5; //pointer to filter array
float * filter6; //pointer to filter array
float * filter7; //pointer to filter array
float *bias1;
float *bias2;
float *bias3;
float *bias4;
float *bias5;
float *bias6;
float *bias7;

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define TILE_SIZE 64
#define TIMES_TO_RUN 50
double t0, t, flops;
float *tensorE;   // output of the optimised FC, compared with tensor10


void conv_2d(float ** in, float ** filter, float **bias, float ** out, unsigned int B,unsigned int Yin, unsigned int Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY, unsigned int MaskX, unsigned int M){

    float temp;

    float *In = *in;
    float *Filter = *filter;
    float *Bias = *bias;
    float *Out = *out;

    unsigned int X=(Xin-(MaskX-StrideX)) / StrideX;
    unsigned int Y=(Yin-(MaskY-StrideY)) / StrideY;

    for (unsigned int b = 0; b < B; b++) { //batch
        for(unsigned int m = 0; m < M; m++){
                for (unsigned int y = 0; y < Y; y++) {			//Output height
                    for (unsigned int x = 0; x < X; x++) {			//Output Width
                        temp = 0.0f;
                        for (unsigned int off_y = 0; off_y < MaskY; off_y++) {
                            for (unsigned int off_x = 0; off_x < MaskX; off_x++) {
                                for(unsigned int d = 0; d < D; d++) {

                                    unsigned int in_subscript = b * (Yin * Xin * D)
                                                                          + (y*StrideY+off_y) * Xin * D
                                                                          + (x*StrideX+off_x) * D
                                                                          + d;
                                    unsigned int filter_subscript = m * MaskY * MaskX * D
                                                                              + off_y * MaskX * D
                                                                              + off_x * D
                                                                              + d;

                                    float s = In[in_subscript];
                                    float w = Filter[filter_subscript];
                                    temp += s * w;


                                }
                            }
                        }

                        unsigned int out_subscript = b * (M * Y * X) +
                                                               y * (M * X) +
                                                               x * M
                                                               + m;

                        Out[out_subscript] = temp + Bias[m];

                    }
                }
            }
         }


/*
    //In case you find the above implementation complicated, it is equivalent to the code below. 
    //So, when you are thinking about optimization perhaps it is easier to study this version of the code instead which is equivalent
    
    for (unsigned int b = 0; b < B; b++) { 
        for(unsigned int m = 0; m < M; m++){
                for (unsigned int y = 0; y < Y; y++) {			
                    for (unsigned int x = 0; x < X; x++) {			
                        temp = 0.0f;
                        for (unsigned int off_y = 0; off_y < MaskY; off_y++) {
                            for (unsigned int off_x = 0; off_x < MaskX; off_x++) {
                                for(unsigned int d = 0; d < D; d++) {
                                    temp += in[b][y*StrideY+off_y][x*StrideX+off_x][d] * filter[m][off_y][off_x][d];
                                }
                            }
                        }
                        out[b][y][x][m] = temp + bias[m];
                    }
                }
            }
        }
    */

}




void max_pooling(float** input, float** output,
                      int batch_size, int in_height, int in_width, int channels,
                      int pool_size, int stride) {

    float *Input = *input;
    float *Output = *output;
    
    int out_height = (in_height - pool_size) / stride + 1;
    int out_width  = (in_width - pool_size) / stride + 1;

    for (int b = 0; b < batch_size; b++) {
        for (int oh = 0; oh < out_height; oh++) {
            for (int ow = 0; ow < out_width; ow++) {
                for (int c = 0; c < channels; c++) {

                    float max_val = -FLT_MAX;
                    for (int ph = 0; ph < pool_size; ph++) {
                        for (int pw = 0; pw < pool_size; pw++) {
                            int h = oh * stride + ph;
                            int w = ow * stride + pw;
                            int in_index = ((b * in_height + h) * in_width + w) * channels + c;
                            max_val = MAX(max_val, Input[in_index]);
                        }
                    }

                    int out_index = ((b * out_height + oh) * out_width + ow) * channels + c;
                    Output[out_index] = max_val;
                }
            }
        }
    }
}


void FC(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {
    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
            float sum = Bias[i];
            for (int j = 0; j < input_dim; j++) {
                sum += Weights[i * input_dim + j] * Input[b * input_dim + j];
            }
            Output[b * output_dim + i] = sum;
        }
    }
}

// Fully connected layer function - the same weights array is used for each batch
// Task E step 1: AVX vectorisation (based on MVM_AVX, without fmadd)
void FC_avx(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {

    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;

__m256 ymm2, num0, num1, num2, num5;
__m128 xmm2;
int j;

    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
num1 =_mm256_setzero_ps();

//8floats at a time
for (j=0; j< ((input_dim / 8) * 8); j += 8) {
num5 = _mm256_loadu_ps(&Input[b*input_dim + j]);
num0 = _mm256_loadu_ps(&Weights[i*input_dim + j]);
num2 = _mm256_mul_ps(num0, num5);
num1 = _mm256_add_ps(num1, num2);}
// horizontal sum of the 8 partial sums
ymm2 = _mm256_permute2f128_ps(num1, num1, 1);
num1 = _mm256_add_ps(num1, ymm2);
num1 = _mm256_hadd_ps(num1, num1);
num1 = _mm256_hadd_ps(num1, num1);
xmm2 = _mm256_extractf128_ps(num1, 0);
_mm_store_ss(&Output[b*output_dim + i], xmm2);

// remainder loop: works for ANY input_dim
            for (; j < input_dim; j++) 
                Output[b*output_dim + i] += Weights[i * input_dim + j] * Input[b * input_dim + j];
            Output[b * output_dim + i] += Bias[i];
        }
    }
}

// Task E step 2: AVX vectorisation (based on MVM_AVX with fmadd)
void FC_fma(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {

    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;

__m256 ymm2, num0, num1, num2, num5;
__m128 xmm2;
int j;

    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
num1 =_mm256_setzero_ps();

//8floats at a time
for (j=0; j< ((input_dim / 8) * 8); j += 8) {
num5 = _mm256_loadu_ps(&Input[b*input_dim + j]);
num0 = _mm256_loadu_ps(&Weights[i*input_dim + j]);
num1 = _mm256_fmadd_ps(num0, num5, num1);}
// horizontal sum of the 8 partial sums
ymm2 = _mm256_permute2f128_ps(num1, num1, 1);
num1 = _mm256_add_ps(num1, ymm2);
num1 = _mm256_hadd_ps(num1, num1);
num1 = _mm256_hadd_ps(num1, num1);
xmm2 = _mm256_extractf128_ps(num1, 0);
_mm_store_ss(&Output[b*output_dim + i], xmm2);

// remainder loop: works for ANY input_dim
            for (; j < input_dim; j++)
                Output[b*output_dim + i] += Weights[i * input_dim + j] * Input[b * input_dim + j];
            Output[b * output_dim + i] += Bias[i];
        }
    }
}
// Task E step 3: register blocking
void FC_regblock(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {

    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;

__m256 ymm1, ymm2, num0, acc0, acc1, acc2, acc3;
__m128 xmm2;
int i, j, r;

    for (int b = 0; b < batch_size; b++) {
for (i = 0; i < ((output_dim / 4) * 4); i += 4) {
acc0 = _mm256_setzero_ps();
acc1 = _mm256_setzero_ps();
acc2 = _mm256_setzero_ps();
acc3 = _mm256_setzero_ps();
for (j = 0; j < ((input_dim / 8) * 8); j += 8) {
ymm1 = _mm256_loadu_ps(&Input[b*input_dim + j]);
ymm2 = _mm256_loadu_ps(&Weights[(i+0)*input_dim + j]);
acc0 = _mm256_fmadd_ps(ymm2, ymm1, acc0);
ymm2 = _mm256_loadu_ps(&Weights[(i+1)*input_dim + j]);
acc1 = _mm256_fmadd_ps(ymm2, ymm1, acc1);
ymm2 = _mm256_loadu_ps(&Weights[(i+2)*input_dim + j]);
acc2 = _mm256_fmadd_ps(ymm2, ymm1, acc2);
ymm2 = _mm256_loadu_ps(&Weights[(i+3)*input_dim + j]);
acc3 = _mm256_fmadd_ps(ymm2, ymm1, acc3);
}
//horizonta sums, one per row
ymm2 = _mm256_permute2f128_ps(acc0, acc0, 1); acc0 = _mm256_add_ps(acc0, ymm2);
acc0 = _mm256_hadd_ps(acc0, acc0); acc0 = _mm256_hadd_ps(acc0, acc0);
xmm2 = _mm256_extractf128_ps(acc0, 0); _mm_store_ss(&Output[b*output_dim + i], xmm2);

ymm2 = _mm256_permute2f128_ps(acc1, acc1, 1); acc1 = _mm256_add_ps(acc1, ymm2);
acc1 = _mm256_hadd_ps(acc1, acc1); acc1 = _mm256_hadd_ps(acc1, acc1);
xmm2 = _mm256_extractf128_ps(acc1, 0); _mm_store_ss(&Output[b*output_dim + i+1], xmm2);

ymm2 = _mm256_permute2f128_ps(acc2, acc2, 1); acc2 = _mm256_add_ps(acc2, ymm2);
acc2 = _mm256_hadd_ps(acc2, acc2); acc2 = _mm256_hadd_ps(acc2, acc2);
xmm2 = _mm256_extractf128_ps(acc2, 0); _mm_store_ss(&Output[b*output_dim + i+2], xmm2);

ymm2 = _mm256_permute2f128_ps(acc3, acc3, 1); acc3 = _mm256_add_ps(acc3, ymm2);
acc3 = _mm256_hadd_ps(acc3, acc3); acc3 = _mm256_hadd_ps(acc3, acc3);
xmm2 = _mm256_extractf128_ps(acc3, 0); _mm_store_ss(&Output[b*output_dim + i+3], xmm2);

// remainder j loop + bias, for each of the 4 rows
for (r=0; r<4; r++){
            for (int jj =j; jj < input_dim; jj++)
                Output[b*output_dim + i+r] += Weights[(i+r) * input_dim + jj] * Input[b * input_dim + jj];
            Output[b * output_dim + i+r] += Bias[i+r];
        }
    }
// remainder rows (if output_dim is not a multiple of 4)
for (; i < output_dim; i++) {
float sum = Bias[i];
for (j = 0; j < input_dim; j++)sum += Weights[i*input_dim + j] * Input[b*input_dim + j];
Output[b*output_dim + i] = sum;
}
}
}

// Task E step 3: register blocking 8
void FC_regblock8(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {

    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;

__m256 ymm1, ymm2, num0, acc0, acc1, acc2, acc3, acc4, acc5, acc6,  acc7;
__m128 xmm2;
int i, j, r;

    for (int b = 0; b < batch_size; b++) {
for (i = 0; i < ((output_dim / 8) * 8); i += 8) {
acc0 = _mm256_setzero_ps();
acc1 = _mm256_setzero_ps();
acc2 = _mm256_setzero_ps();
acc3 = _mm256_setzero_ps();
acc4 = _mm256_setzero_ps();
acc5 = _mm256_setzero_ps();
acc6 = _mm256_setzero_ps();
acc7 = _mm256_setzero_ps();
for (j = 0; j < ((input_dim / 8) * 8); j += 8) {
ymm1 = _mm256_loadu_ps(&Input[b*input_dim + j]);
ymm2 = _mm256_loadu_ps(&Weights[(i+0)*input_dim + j]);
acc0 = _mm256_fmadd_ps(ymm2, ymm1, acc0);
ymm2 = _mm256_loadu_ps(&Weights[(i+1)*input_dim + j]);
acc1 = _mm256_fmadd_ps(ymm2, ymm1, acc1);
ymm2 = _mm256_loadu_ps(&Weights[(i+2)*input_dim + j]);
acc2 = _mm256_fmadd_ps(ymm2, ymm1, acc2);
ymm2 = _mm256_loadu_ps(&Weights[(i+3)*input_dim + j]);
acc3 = _mm256_fmadd_ps(ymm2, ymm1, acc3);
ymm2 = _mm256_loadu_ps(&Weights[(i+4)*input_dim + j]);
acc4 = _mm256_fmadd_ps(ymm2, ymm1, acc4);
ymm2 = _mm256_loadu_ps(&Weights[(i+5)*input_dim + j]);
acc5 = _mm256_fmadd_ps(ymm2, ymm1, acc5);
ymm2 = _mm256_loadu_ps(&Weights[(i+6)*input_dim + j]);
acc6 = _mm256_fmadd_ps(ymm2, ymm1, acc6);
ymm2 = _mm256_loadu_ps(&Weights[(i+7)*input_dim + j]);
acc7 = _mm256_fmadd_ps(ymm2, ymm1, acc7);
}
//horizonta sums, one per row
ymm2 = _mm256_permute2f128_ps(acc0, acc0, 1); acc0 = _mm256_add_ps(acc0, ymm2);
acc0 = _mm256_hadd_ps(acc0, acc0); acc0 = _mm256_hadd_ps(acc0, acc0);
xmm2 = _mm256_extractf128_ps(acc0, 0); _mm_store_ss(&Output[b*output_dim + i], xmm2);

ymm2 = _mm256_permute2f128_ps(acc1, acc1, 1); acc1 = _mm256_add_ps(acc1, ymm2);
acc1 = _mm256_hadd_ps(acc1, acc1); acc1 = _mm256_hadd_ps(acc1, acc1);
xmm2 = _mm256_extractf128_ps(acc1, 0); _mm_store_ss(&Output[b*output_dim + i+1], xmm2);

ymm2 = _mm256_permute2f128_ps(acc2, acc2, 1); acc2 = _mm256_add_ps(acc2, ymm2);
acc2 = _mm256_hadd_ps(acc2, acc2); acc2 = _mm256_hadd_ps(acc2, acc2);
xmm2 = _mm256_extractf128_ps(acc2, 0); _mm_store_ss(&Output[b*output_dim + i+2], xmm2);

ymm2 = _mm256_permute2f128_ps(acc3, acc3, 1); acc3 = _mm256_add_ps(acc3, ymm2);
acc3 = _mm256_hadd_ps(acc3, acc3); acc3 = _mm256_hadd_ps(acc3, acc3);
xmm2 = _mm256_extractf128_ps(acc3, 0); _mm_store_ss(&Output[b*output_dim + i+3], xmm2);

ymm2 = _mm256_permute2f128_ps(acc4, acc4, 1); acc4 = _mm256_add_ps(acc4, ymm2);
acc4 = _mm256_hadd_ps(acc4, acc4); acc4 = _mm256_hadd_ps(acc4, acc4);
xmm2 = _mm256_extractf128_ps(acc4, 0); _mm_store_ss(&Output[b*output_dim + i+4], xmm2);

ymm2 = _mm256_permute2f128_ps(acc5, acc5, 1); acc5 = _mm256_add_ps(acc5, ymm2);
acc5 = _mm256_hadd_ps(acc5, acc5); acc5 = _mm256_hadd_ps(acc5, acc5);
xmm2 = _mm256_extractf128_ps(acc5, 0); _mm_store_ss(&Output[b*output_dim + i+5], xmm2);

ymm2 = _mm256_permute2f128_ps(acc6, acc6, 1); acc6 = _mm256_add_ps(acc6, ymm2);
acc6 = _mm256_hadd_ps(acc6, acc6); acc6 = _mm256_hadd_ps(acc6, acc6);
xmm2 = _mm256_extractf128_ps(acc6, 0); _mm_store_ss(&Output[b*output_dim + i+6], xmm2);

ymm2 = _mm256_permute2f128_ps(acc7, acc7, 1); acc7 = _mm256_add_ps(acc7, ymm2);
acc7 = _mm256_hadd_ps(acc7, acc7); acc7 = _mm256_hadd_ps(acc7, acc7);
xmm2 = _mm256_extractf128_ps(acc7, 0); _mm_store_ss(&Output[b*output_dim + i+7], xmm2);

// remainder j loop + bias, for each of the 4 rows
for (r=0; r<8; r++){
            for (int jj =j; jj < input_dim; jj++)
                Output[b*output_dim + i+r] += Weights[(i+r) * input_dim + jj] * Input[b * input_dim + jj];
            Output[b * output_dim + i+r] += Bias[i+r];
        }
    }
// remainder rows (if output_dim is not a multiple of 4)
for (; i < output_dim; i++) {
float sum = Bias[i];
for (j = 0; j < input_dim; j++)sum += Weights[i*input_dim + j] * Input[b*input_dim + j];
Output[b*output_dim + i] = sum;
}
}
}

// Task E step 3: register blocking 8
void FC_aligned(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int output_dim) {
// rows not aligned -> loadu is needed
if (input_dim % 8 != 0) {
FC_regblock8(input, weights, bias, output, batch_size, input_dim, output_dim);
return;
}

    float *Input = *input;
    float *Weights = *weights;
    float *Bias = *bias;
    float *Output = *output;

__m256 ymm1, ymm2, num0, acc0, acc1, acc2, acc3, acc4, acc5, acc6,  acc7;
__m128 xmm2;
int i, j, r;

    for (int b = 0; b < batch_size; b++) {
for (i = 0; i < ((output_dim / 8) * 8); i += 8) {
acc0 = _mm256_setzero_ps();
acc1 = _mm256_setzero_ps();
acc2 = _mm256_setzero_ps();
acc3 = _mm256_setzero_ps();
acc4 = _mm256_setzero_ps();
acc5 = _mm256_setzero_ps();
acc6 = _mm256_setzero_ps();
acc7 = _mm256_setzero_ps();
for (j = 0; j < ((input_dim / 8) * 8); j += 8) {
ymm1 = _mm256_load_ps(&Input[b*input_dim + j]);
ymm2 = _mm256_load_ps(&Weights[(i+0)*input_dim + j]);
acc0 = _mm256_fmadd_ps(ymm2, ymm1, acc0);
ymm2 = _mm256_load_ps(&Weights[(i+1)*input_dim + j]);
acc1 = _mm256_fmadd_ps(ymm2, ymm1, acc1);
ymm2 = _mm256_load_ps(&Weights[(i+2)*input_dim + j]);
acc2 = _mm256_fmadd_ps(ymm2, ymm1, acc2);
ymm2 = _mm256_load_ps(&Weights[(i+3)*input_dim + j]);
acc3 = _mm256_fmadd_ps(ymm2, ymm1, acc3);
ymm2 = _mm256_load_ps(&Weights[(i+4)*input_dim + j]);
acc4 = _mm256_fmadd_ps(ymm2, ymm1, acc4);
ymm2 = _mm256_load_ps(&Weights[(i+5)*input_dim + j]);
acc5 = _mm256_fmadd_ps(ymm2, ymm1, acc5);
ymm2 = _mm256_load_ps(&Weights[(i+6)*input_dim + j]);
acc6 = _mm256_fmadd_ps(ymm2, ymm1, acc6);
ymm2 = _mm256_load_ps(&Weights[(i+7)*input_dim + j]);
acc7 = _mm256_fmadd_ps(ymm2, ymm1, acc7);
}
//horizonta sums, one per row
ymm2 = _mm256_permute2f128_ps(acc0, acc0, 1); acc0 = _mm256_add_ps(acc0, ymm2);
acc0 = _mm256_hadd_ps(acc0, acc0); acc0 = _mm256_hadd_ps(acc0, acc0);
xmm2 = _mm256_extractf128_ps(acc0, 0); _mm_store_ss(&Output[b*output_dim + i], xmm2);

ymm2 = _mm256_permute2f128_ps(acc1, acc1, 1); acc1 = _mm256_add_ps(acc1, ymm2);
acc1 = _mm256_hadd_ps(acc1, acc1); acc1 = _mm256_hadd_ps(acc1, acc1);
xmm2 = _mm256_extractf128_ps(acc1, 0); _mm_store_ss(&Output[b*output_dim + i+1], xmm2);

ymm2 = _mm256_permute2f128_ps(acc2, acc2, 1); acc2 = _mm256_add_ps(acc2, ymm2);
acc2 = _mm256_hadd_ps(acc2, acc2); acc2 = _mm256_hadd_ps(acc2, acc2);
xmm2 = _mm256_extractf128_ps(acc2, 0); _mm_store_ss(&Output[b*output_dim + i+2], xmm2);

ymm2 = _mm256_permute2f128_ps(acc3, acc3, 1); acc3 = _mm256_add_ps(acc3, ymm2);
acc3 = _mm256_hadd_ps(acc3, acc3); acc3 = _mm256_hadd_ps(acc3, acc3);
xmm2 = _mm256_extractf128_ps(acc3, 0); _mm_store_ss(&Output[b*output_dim + i+3], xmm2);

ymm2 = _mm256_permute2f128_ps(acc4, acc4, 1); acc4 = _mm256_add_ps(acc4, ymm2);
acc4 = _mm256_hadd_ps(acc4, acc4); acc4 = _mm256_hadd_ps(acc4, acc4);
xmm2 = _mm256_extractf128_ps(acc4, 0); _mm_store_ss(&Output[b*output_dim + i+4], xmm2);

ymm2 = _mm256_permute2f128_ps(acc5, acc5, 1); acc5 = _mm256_add_ps(acc5, ymm2);
acc5 = _mm256_hadd_ps(acc5, acc5); acc5 = _mm256_hadd_ps(acc5, acc5);
xmm2 = _mm256_extractf128_ps(acc5, 0); _mm_store_ss(&Output[b*output_dim + i+5], xmm2);

ymm2 = _mm256_permute2f128_ps(acc6, acc6, 1); acc6 = _mm256_add_ps(acc6, ymm2);
acc6 = _mm256_hadd_ps(acc6, acc6); acc6 = _mm256_hadd_ps(acc6, acc6);
xmm2 = _mm256_extractf128_ps(acc6, 0); _mm_store_ss(&Output[b*output_dim + i+6], xmm2);

ymm2 = _mm256_permute2f128_ps(acc7, acc7, 1); acc7 = _mm256_add_ps(acc7, ymm2);
acc7 = _mm256_hadd_ps(acc7, acc7); acc7 = _mm256_hadd_ps(acc7, acc7);
xmm2 = _mm256_extractf128_ps(acc7, 0); _mm_store_ss(&Output[b*output_dim + i+7], xmm2);

// remainder j loop + bias, for each of the 4 rows
for (r=0; r<8; r++){
            for (int jj =j; jj < input_dim; jj++)
                Output[b*output_dim + i+r] += Weights[(i+r) * input_dim + jj] * Input[b * input_dim + jj];
            Output[b * output_dim + i+r] += Bias[i+r];
        }
    }
// remainder rows (if output_dim is not a multiple of 4)
for (; i < output_dim; i++) {
float sum = Bias[i];
for (j = 0; j < input_dim; j++)sum += Weights[i*input_dim + j] * Input[b*input_dim + j];
Output[b*output_dim + i] = sum;
}
}
}

void ReLU(float**input, float** output,
               int batch_size, int height, int width, int channels) {
    float *Input = *input;
    float *Output = *output;
    int index = 0;
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                for (int c = 0; c < channels; c++) {
                    index = ((b * height + h) * width + w) * channels + c;
                    
                    if ( Input[index] > 0 )
                     Output[index] = Input[index];
                    else 
                      Output[index] = 0.0f; 

                }
            }
        }
    }
    
        /*
    //In case you find the above implementation complicated, it is equivalent to the code below. 
    //So, when you are thinking about optimization perhaps it is easier to study this version of the code instead which is equivalent
    
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                for (int c = 0; c < channels; c++) {                   
                    if ( input[b][h][w][c] > 0 )
                     output[b][h][w][c] = input[b][h][w][c];
                    else 
                     output[b][h][w][c] = 0.0f; 
                }
            }
        }
    */
    
    
}



void create_load_bias(float** bias, const unsigned int M){

    *bias = (float *) malloc( M * sizeof(float));
    if (*bias==NULL) {
        printf("\nerror with malloc allocating bias array");
        exit(EXIT_FAILURE);
    }

    for (unsigned int i=0; i<M; i++){
        (*bias)[i]=(float) (i % 99) + 0.41f;
        //*(bias_array_FP+i)=((float) (rand() % 5)) + 1;
        //  *(bias_array_FP+i)=0.0f;
        // printf("  %d",*(in+i));
    }



}


void create_load_filter(float** filter, const unsigned int M, const unsigned int D, const unsigned int MaskX, const unsigned int MaskY){

    unsigned int filter_size= M*D*MaskX*MaskY;
    unsigned int y,x,m,d,offset,cnt=0;

    *filter = (float *) malloc( filter_size * sizeof(float));
    if (*filter==NULL) {
        printf("\nerror with malloc allocating filter array");
        exit(EXIT_FAILURE);
    }



    //read the filter array
    for (m=0;m<M;m++)
        for (y=0;y<MaskY;y++)
            for (x=0;x<MaskX;x++){
                //printf("\n");
                for (d=0;d<D;d++){
                    offset=m * MaskY*MaskX*D +
                           y * MaskX*D +
                           x*D + d;

                    (*filter)[offset]= (float) (((int)m-(int)y-(int)x+(int)(d % 33)) % 33) * 0.001f + 0.00097f;
                      cnt++;
                }}

}


void create_load_input_tensor(float** input, unsigned int B,unsigned int Yin, unsigned int Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY, unsigned int MaskX, unsigned int M){

    unsigned long long int input_size= (unsigned long long int) B * D * Yin * Xin;
    
    unsigned int X=(Xin-(MaskX-StrideX)) / StrideX;
    unsigned int Y=(Yin-(MaskY-StrideY)) / StrideY;
    
    unsigned long long int output_size=(unsigned long long int) B * M * Y * X;
    unsigned long long int in_subscript,out_subscript;

    *input = (float *) malloc( input_size * sizeof(float));
    if (*input==NULL) {
        printf("\nerror with malloc allocating input array");
        exit(EXIT_FAILURE);
    }


    for (int b = 0; b < B; b++)
        for (int y = 0; y < Yin; y++)
            for (int x = 0; x < Xin; x ++)
                for (unsigned int d = 0; d < D; d++) {
                    in_subscript = (unsigned long long int) b * (Yin * Xin * D)
                                   + (y ) * Xin * D
                                   + (x ) * D + d;

                    (*input)[in_subscript] =  ( (float) ((b-y-x+d) % 50) ) + 0.73f;
                }


}



void create_load_output_tensor(float** output, unsigned int B,unsigned int Y, unsigned int X, unsigned int M){
   
    unsigned long long int output_size=(unsigned long long int) B * M * Y * X;
    unsigned long long int in_subscript,out_subscript;


    *output = (float *) malloc( output_size * sizeof(float));
    if (*output==NULL) {
        printf("\nerror with malloc allocating output array");
        exit(EXIT_FAILURE);
    }


    for (int b = 0; b < B; b++)
        for (int y = 0; y < Y; y++)
            for (int x = 0; x < X; x ++)
                for (unsigned int m = 0; m < M; m++) {
                    out_subscript = (unsigned long long int) b * (M * Y * X) +
                                    y * (M * X) +
                                    x * M
                                    + m;

                    (*output)[out_subscript]=0.0f;
                }


}


void deallocate_memory(){

free(tensor1);
free(tensor2);
free(tensor3);
free(tensor4);
free(tensor5);
free(tensor6);
free(tensor7);
free(tensor8);
free(tensor9);
free(tensor10);
free(tensor11);

free(filter1);
free(filter2);
free(filter3);
free(filter4);
free(filter5);
free(filter6);
free(filter7);

free(bias1);
free(bias2);
free(bias3);
free(bias4);
free(bias5);
free(bias6);
free(bias7);

}

void compare(float *ref, float *test, int n) {
    for (int i = 0; i < n; i++)
        if (fabsf(ref[i] - test[i]) > 0.001f * fabsf(ref[i])) {
            printf("WRONG at %d: %f vs %f\n", i, ref[i], test[i]);
            return;
        }
    printf("Output correct\n");
}
void cnn(){

unsigned int batch_size=1;//INPUT

//LAYER #1 conv2d [batch, 128, 128, 3, 2, 2, 5, 5, 64]
create_load_input_tensor(&tensor1,batch_size,128,128,3,2,2,5,5,64);
create_load_output_tensor(&tensor2,batch_size,62,62,64);
create_load_filter(&filter1,64,3,5,5);
create_load_bias(&bias1,64);
conv_2d(&tensor1,&filter1,&bias1,&tensor2,batch_size,128,128,3,2,2,5,5,64);

//LAYER #2 - ReLU 	[batch, 62, 62, 64]
ReLU(&tensor2,&tensor2,batch_size,62,62,64);

//LAYER #3 - pooling 2,2 [batch, 64, 31, 31]
create_load_output_tensor(&tensor3,batch_size,31,31,64);
max_pooling(&tensor2,&tensor3, batch_size, 62, 62, 64,2,2);

//LAYER #4 - conv2d [batch, 31, 31, 64, 1, 1, 3, 3, 128]
create_load_output_tensor(&tensor4,batch_size,29,29,128);
create_load_filter(&filter2,128,64,3,3);
create_load_bias(&bias2,128);
conv_2d(&tensor3,&filter2,&bias2,&tensor4,batch_size,31,31,64,1,1,3,3,128);

//LAYER #5 - ReLU
ReLU(&tensor4,&tensor4,batch_size,29,29,128);

//LAYER #6 - pooling 2,2 [batch, 128, 14, 14]
create_load_output_tensor(&tensor5,batch_size,14,14,128);
max_pooling(&tensor4,&tensor5, batch_size, 29, 29, 128,2,2);

//LAYER #7 - conv2d [batch, 14, 14, 128, 1, 1, 3, 3, 256]
create_load_output_tensor(&tensor6,batch_size,12,12,256);
create_load_filter(&filter3,256,128,3,3);
create_load_bias(&bias3,256);
conv_2d(&tensor5,&filter3,&bias3,&tensor6,batch_size,14,14,128,1,1,3,3,256);

//LAYER #8 - ReLU
ReLU(&tensor6,&tensor6,batch_size,12,12,256);

//LAYER #9 - conv2d [batch, 12, 12, 256, 1, 1, 3, 3, 256]
create_load_output_tensor(&tensor7,batch_size,10,10,256);
create_load_filter(&filter4,256,256,3,3);
create_load_bias(&bias4,256);
conv_2d(&tensor6,&filter4,&bias4,&tensor7,batch_size,12,12,256,1,1,3,3,256);

//LAYER #10 - ReLU
ReLU(&tensor7,&tensor7,batch_size,10,10,256);

//LAYER #11 - conv2d [batch, 10, 10, 256, 1, 1, 3, 3, 512]
create_load_output_tensor(&tensor8,batch_size,8,8,512);
create_load_filter(&filter5,512,256,3,3);
create_load_bias(&bias5,512);
conv_2d(&tensor7,&filter5,&bias5,&tensor8,batch_size,10,10,256,1,1,3,3,512);

//LAYER #12 - ReLU
ReLU(&tensor8,&tensor8,batch_size,8,8,512);

//LAYER #13 - pooling 2,2 [batch, 512, 4, 4]
create_load_output_tensor(&tensor9,batch_size,4,4,512);
max_pooling(&tensor8,&tensor9, batch_size, 8, 8, 512,2,2);

//LAYER #14 - flatten [batch, 512 * 4 * 4 = 8192]
//the tensor is stored as an 1D array in memory, thus no action is needed. 

//LAYER #15 - FC [batch,8192,4096]
create_load_output_tensor(&tensor10,batch_size,1,1,4096);
create_load_filter(&filter6,8192,4096,1,1);
create_load_bias(&bias6,4096);
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
    FC(&tensor9, &filter6, &bias6, &tensor10, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0) / TIMES_TO_RUN;
flops = 2.0 * 8192 * 4096;
printf("FC original: %f s, %f GFLOP/s\n", t, flops / t / 1e9);

//timer FC_avx
create_load_output_tensor(&tensorE, batch_size, 1, 1, 4096);
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
FC_avx(&tensor9, &filter6, &bias6, &tensorE, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0) / TIMES_TO_RUN;
printf("FC AVX: %f s, %f GFLOP/s\n", t, flops / t / 1e9);
compare(tensor10, tensorE, 4096);

//timer FC_fma(AVX+FMA)
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
FC_fma(&tensor9, &filter6, &bias6, &tensorE, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0) / TIMES_TO_RUN;
printf("FC FMA: %f s, %f GFLOP/s\n", t, flops / t / 1e9);
compare(tensor10, tensorE, 4096);

//time FC_regblock (AVX + FMA + register blocking)
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
    FC_regblock(&tensor9, &filter6, &bias6, &tensorE, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0) / TIMES_TO_RUN;
printf("FC RegBlock: %f s, %f GFLOP/s\n", t, flops / t / 1e9);
compare(tensor10, tensorE, 4096);

//Time FC_regblock8 (AVX + FMA + register blocking factor 8)
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
    FC_regblock8(&tensor9, &filter6, &bias6, &tensorE, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0) / TIMES_TO_RUN;
printf("FC RegBlock8: %f s, %f GFLOP/s\n", t, flops / t / 1e9);
compare(tensor10, tensorE, 4096);

// aligned (64-byte)
float *filter6_al = _mm_malloc(4096 * 8192 * sizeof(float), 64);
float *tensor9_al = _mm_malloc(batch_size * 8192 * sizeof(float), 64);
memcpy(filter6_al, filter6, 4096 * 8192 * sizeof(float));
memcpy(tensor9_al, tensor9, batch_size * 8192 * sizeof(float));

//time FC_aligned
t0 = omp_get_wtime();
for (int r = 0; r < TIMES_TO_RUN; r++)
FC_aligned(&tensor9_al, &filter6_al, &bias6, &tensorE, batch_size, 8192, 4096);
t = (omp_get_wtime() - t0)/ TIMES_TO_RUN;
printf("FC Aligned: %f s, %f GFLOP/s\n", t, flops / t / 1e9);
compare(tensor10, tensorE, 4096);

_mm_free(filter6_al);
_mm_free(tensor9_al);

//LAYER #16 - 2d ReLU [batch, 4096]
ReLU(&tensor10,&tensor10,batch_size,1,1,4096);

//LAYER #17 - FC [batch, 4096,10]
create_load_output_tensor(&tensor11,batch_size,1,1,10);
create_load_filter(&filter7,4096,10,1,1);
create_load_bias(&bias7,10);
FC(&tensor10, &filter7, &bias7, &tensor11, batch_size, 4096, 10);

deallocate_memory();

}



int main() {

double start_time, run_time;


start_time = omp_get_wtime();

cnn();

run_time = (omp_get_wtime() - start_time);
printf("\n\nThe model's latency is %f seconds\n",  run_time);

    
return 0;
}


