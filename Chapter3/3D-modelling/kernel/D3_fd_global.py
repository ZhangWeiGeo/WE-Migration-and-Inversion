# Generated from /home/zhangjiwei/pyfunc/func_kernel/kernel/D3_fd_global.cu
D3_fd_global = '''



__constant__ const float pi =3.141526;
__constant__ const float pai=3.141526;




extern "C" __global__ void lap_3D(float* input, float* output, float* coe, int dimx, int dimy, int dimz, float dx, float dy, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iy = blockIdx.y*blockDim.y+threadIdx.y;
        int iz = blockIdx.z*blockDim.z+threadIdx.z;
        
        int in_idx;
        int dimxdimy;

        if((ix<dimx)&&(iy<dimy)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimy=dimy+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iy=iy+radius;
                iz=iz+radius;
                
                dimxdimy = dimx*dimy;
				in_idx = iz*dimxdimy + iy*dimx +ix;

                float    sumx=0.0f, sumy=0.0f, sumz=0.0f;
                sumx = coe[0] * input[in_idx];
                sumy = sumx;
                sumz = sumx;
                
                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] + input[in_idx - (ij)]);
                    sumy = sumy + coe[ij] * (input[in_idx + (ij)*dimx] + input[in_idx - (ij)*dimx]);
                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimxdimy] + input[in_idx - (ij)*dimxdimy]);
                }

                output[in_idx] = 1.0f *  sumx * dx + 1.0f *  sumy * dy + 1.0f *  sumz * dz;
        }
}


/* dxx_dyy_dzz_3D
 * Compute three individual second spatial derivatives in ONE kernel pass.
 * Reads input only once (vs. three separate passes for dxx_3D+dyy_3D+dzz_3D).
 * Each derivative is written to its own output array for C-PML use.
 */
extern "C" __global__ void dxx_dyy_dzz_3D(
    float* input,
    float* output_dxx, float* output_dyy, float* output_dzz,
    float* coe,
    int dimx, int dimy, int dimz,
    float dx2_inv, float dy2_inv, float dz2_inv,
    int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iy = blockIdx.y*blockDim.y+threadIdx.y;
        int iz = blockIdx.z*blockDim.z+threadIdx.z;

        if((ix<dimx)&&(iy<dimy)&&(iz<dimz))
        {
                dimx = dimx + 2*radius;
                dimy = dimy + 2*radius;
                dimz = dimz + 2*radius;

                ix = ix + radius;
                iy = iy + radius;
                iz = iz + radius;

                int dimxdimy = dimx * dimy;
                int in_idx   = iz*dimxdimy + iy*dimx + ix;

                float sumx = coe[0] * input[in_idx];
                float sumy = sumx;
                float sumz = sumx;

                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx += coe[ij] * (input[in_idx + ij]           + input[in_idx - ij]);
                    sumy += coe[ij] * (input[in_idx + ij*dimx]      + input[in_idx - ij*dimx]);
                    sumz += coe[ij] * (input[in_idx + ij*dimxdimy]  + input[in_idx - ij*dimxdimy]);
                }

                output_dxx[in_idx] = sumx * dx2_inv;
                output_dyy[in_idx] = sumy * dy2_inv;
                output_dzz[in_idx] = sumz * dz2_inv;
        }
}

'''