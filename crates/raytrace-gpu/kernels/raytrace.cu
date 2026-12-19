extern "C" {

#define MAX_SVP 256

__global__ void raytrace_fp64(
    const double* __restrict__ svp_z,
    const double* __restrict__ svp_c,
    int n_svp,
    const double* __restrict__ z0_arr,
    const double* __restrict__ theta0_arr,
    const double* __restrict__ twtt_arr,
    double* __restrict__ z_out,
    double* __restrict__ r_out,
    int n_rays
) {
    __shared__ double s_z[MAX_SVP];
    __shared__ double s_c[MAX_SVP];
    int tid = threadIdx.x;
    for (int i = tid; i < n_svp && i < MAX_SVP; i += blockDim.x) {
        s_z[i] = svp_z[i];
        s_c[i] = svp_c[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    double z0 = z0_arr[idx];
    double theta0 = theta0_arr[idx];
    double twtt = twtt_arr[idx];

    if (n_svp < 2 || twtt <= 0.0) {
        z_out[idx] = z0;
        r_out[idx] = 0.0;
        return;
    }

    double sign = (theta0 < 0.0) ? -1.0 : 1.0;
    double abs_th = fabs(theta0);
    if (abs_th > 1.570796325) abs_th = 1.570796325;
    double t_rem = 0.5 * twtt;

    int k = 0;
    double z_cur = z0;
    double c_cur;
    if (z0 <= s_z[0]) {
        k = 0;
        c_cur = s_c[0];
    } else if (z0 >= s_z[n_svp - 1]) {
        k = n_svp - 1;
        c_cur = s_c[n_svp - 1];
    } else {
        while (k + 1 < n_svp && s_z[k + 1] <= z0) {
            k++;
        }
        double dz_l = s_z[k + 1] - s_z[k];
        double g0 = (s_c[k + 1] - s_c[k]) / dz_l;
        c_cur = s_c[k] + g0 * (z0 - s_z[k]);
    }

    double p = sin(abs_th) / c_cur;
    double r_acc = 0.0;

    while (t_rem > 0.0) {
        double sin_th = p * c_cur;
        if (sin_th < 0.0) sin_th = 0.0;
        if (sin_th > 1.0) sin_th = 1.0;
        double cos_th = sqrt(fmax(0.0, 1.0 - sin_th * sin_th));

        if (k + 1 >= n_svp) {
            r_acc += c_cur * t_rem * sin_th;
            z_cur += c_cur * t_rem * cos_th;
            break;
        }

        double z_next = s_z[k + 1];
        double c_next = s_c[k + 1];
        double dz = z_next - z_cur;
        if (dz <= 0.0) {
            k++;
            continue;
        }
        double g = (c_next - c_cur) / dz;

        if (fabs(g) < 1e-7) {
            double vz = c_cur * cos_th;
            if (vz <= 1e-15) {
                r_acc += c_cur * t_rem * sin_th;
                break;
            }
            double dt_layer = dz / vz;
            if (t_rem <= dt_layer) {
                r_acc += c_cur * t_rem * sin_th;
                z_cur += vz * t_rem;
                break;
            } else {
                r_acc += c_cur * dt_layer * sin_th;
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        } else if (p < 1e-15) {
            double dt_layer = log(c_next / c_cur) / g;
            if (t_rem <= dt_layer) {
                z_cur += c_cur * (exp(g * t_rem) - 1.0) / g;
                break;
            } else {
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        } else {
            double sin_next = p * c_next;
            if (sin_next >= 1.0) {
                double u0 = sin_th / (1.0 + cos_th);
                double dt_turn = (-log(u0)) / g;
                if (t_rem <= dt_turn) {
                    double uf = u0 * exp(g * t_rem);
                    double denom = 1.0 + uf * uf;
                    double sin_f = (2.0 * uf) / denom;
                    double cos_f = (1.0 - uf * uf) / denom;
                    r_acc += (cos_th - cos_f) / (p * g);
                    z_cur += (sin_f - sin_th) / (p * g);
                } else {
                    r_acc += cos_th / (p * g);
                    z_cur += (1.0 - sin_th) / (p * g);
                }
                break;
            }
            double cos_next = sqrt(fmax(0.0, 1.0 - sin_next * sin_next));
            double dt_layer = log((c_next * (1.0 + cos_th)) / (c_cur * (1.0 + cos_next))) / g;
            if (t_rem <= dt_layer) {
                double u0 = sin_th / (1.0 + cos_th);
                double uf = u0 * exp(g * t_rem);
                double denom = 1.0 + uf * uf;
                double sin_f = (2.0 * uf) / denom;
                double cos_f = (1.0 - uf * uf) / denom;
                r_acc += (cos_th - cos_f) / (p * g);
                z_cur += (sin_f - sin_th) / (p * g);
                break;
            } else {
                r_acc += (cos_th - cos_next) / (p * g);
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        }
    }

    z_out[idx] = z_cur;
    r_out[idx] = sign * r_acc;
}

__global__ void raytrace_fp32(
    const float* __restrict__ svp_z,
    const float* __restrict__ svp_c,
    int n_svp,
    const float* __restrict__ z0_arr,
    const float* __restrict__ theta0_arr,
    const float* __restrict__ twtt_arr,
    float* __restrict__ z_out,
    float* __restrict__ r_out,
    int n_rays
) {
    __shared__ float s_z[MAX_SVP];
    __shared__ float s_c[MAX_SVP];
    int tid = threadIdx.x;
    for (int i = tid; i < n_svp && i < MAX_SVP; i += blockDim.x) {
        s_z[i] = svp_z[i];
        s_c[i] = svp_c[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    float z0 = z0_arr[idx];
    float theta0 = theta0_arr[idx];
    float twtt = twtt_arr[idx];

    if (n_svp < 2 || twtt <= 0.0f) {
        z_out[idx] = z0;
        r_out[idx] = 0.0f;
        return;
    }

    float sign = (theta0 < 0.0f) ? -1.0f : 1.0f;
    float abs_th = fabsf(theta0);
    if (abs_th > 1.570796f) abs_th = 1.570796f;
    float t_rem = 0.5f * twtt;

    int k = 0;
    float z_cur = z0;
    float c_cur;
    if (z0 <= s_z[0]) {
        k = 0;
        c_cur = s_c[0];
    } else if (z0 >= s_z[n_svp - 1]) {
        k = n_svp - 1;
        c_cur = s_c[n_svp - 1];
    } else {
        while (k + 1 < n_svp && s_z[k + 1] <= z0) {
            k++;
        }
        float dz_l = s_z[k + 1] - s_z[k];
        float g0 = (s_c[k + 1] - s_c[k]) / dz_l;
        c_cur = s_c[k] + g0 * (z0 - s_z[k]);
    }

    float p = sinf(abs_th) / c_cur;
    float r_acc = 0.0f;

    while (t_rem > 0.0f) {
        float sin_th = p * c_cur;
        if (sin_th < 0.0f) sin_th = 0.0f;
        if (sin_th > 1.0f) sin_th = 1.0f;
        float cos_th = sqrtf(fmaxf(0.0f, 1.0f - sin_th * sin_th));

        if (k + 1 >= n_svp) {
            r_acc += c_cur * t_rem * sin_th;
            z_cur += c_cur * t_rem * cos_th;
            break;
        }

        float z_next = s_z[k + 1];
        float c_next = s_c[k + 1];
        float dz = z_next - z_cur;
        if (dz <= 0.0f) {
            k++;
            continue;
        }
        float g = (c_next - c_cur) / dz;

        if (fabsf(g) < 1e-3f) {
            float vz = c_cur * cos_th;
            if (vz <= 1e-9f) {
                r_acc += c_cur * t_rem * sin_th;
                break;
            }
            float dt_layer = dz / vz;
            if (t_rem <= dt_layer) {
                r_acc += c_cur * t_rem * sin_th;
                z_cur += vz * t_rem;
                break;
            } else {
                r_acc += c_cur * dt_layer * sin_th;
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        } else if (p < 1e-7f) {
            float dt_layer = logf(c_next / c_cur) / g;
            if (t_rem <= dt_layer) {
                z_cur += c_cur * (expf(g * t_rem) - 1.0f) / g;
                break;
            } else {
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        } else {
            float sin_next = p * c_next;
            if (sin_next >= 1.0f) {
                float u0 = sin_th / (1.0f + cos_th);
                float dt_turn = (-logf(u0)) / g;
                if (t_rem <= dt_turn) {
                    float uf = u0 * expf(g * t_rem);
                    float denom = 1.0f + uf * uf;
                    float sin_f = (2.0f * uf) / denom;
                    float cos_f = (1.0f - uf * uf) / denom;
                    r_acc += (cos_th - cos_f) / (p * g);
                    z_cur += (sin_f - sin_th) / (p * g);
                } else {
                    r_acc += cos_th / (p * g);
                    z_cur += (1.0f - sin_th) / (p * g);
                }
                break;
            }
            float cos_next = sqrtf(fmaxf(0.0f, 1.0f - sin_next * sin_next));
            float dt_layer = logf((c_next * (1.0f + cos_th)) / (c_cur * (1.0f + cos_next))) / g;
            if (t_rem <= dt_layer) {
                float u0 = sin_th / (1.0f + cos_th);
                float uf = u0 * expf(g * t_rem);
                float denom = 1.0f + uf * uf;
                float sin_f = (2.0f * uf) / denom;
                float cos_f = (1.0f - uf * uf) / denom;
                r_acc += (cos_th - cos_f) / (p * g);
                z_cur += (sin_f - sin_th) / (p * g);
                break;
            } else {
                r_acc += (cos_th - cos_next) / (p * g);
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k++;
            }
        }
    }

    z_out[idx] = z_cur;
    r_out[idx] = sign * r_acc;
}

__global__ void boresight_accumulate(
    const float* __restrict__ x_world,
    const float* __restrict__ y_world,
    const float* __restrict__ y_across,
    const float* __restrict__ z_orig,
    const float* __restrict__ heading_rad,
    int n_pts,
    float d_roll_rad,
    float x_min,
    float y_min,
    float inv_cell,
    int nx,
    int ny,
    double* __restrict__ grid_sum,
    double* __restrict__ grid_sum2,
    unsigned int* __restrict__ grid_cnt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pts) return;

    float y_ac = y_across[idx];
    float z = z_orig[idx];
    float c = cosf(d_roll_rad);
    float s = sinf(d_roll_rad);

    float z_new = z * c + y_ac * s;
    float dy_ac = (y_ac * c - z * s) - y_ac;

    float h = heading_rad[idx];
    float e_new = x_world[idx] + dy_ac * cosf(h);
    float n_new = y_world[idx] - dy_ac * sinf(h);

    int gx = (int)floorf((e_new - x_min) * inv_cell);
    int gy = (int)floorf((n_new - y_min) * inv_cell);
    if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
        int cell = gy * nx + gx;
        double zd = (double)z_new;
        atomicAdd(&grid_sum[cell], zd);
        atomicAdd(&grid_sum2[cell], zd * zd);
        atomicAdd(&grid_cnt[cell], 1u);
    }
}



__global__ void zero_grid_buffers(
    double* __restrict__ s1,
    double* __restrict__ s21,
    unsigned int* __restrict__ c1,
    double* __restrict__ s2,
    double* __restrict__ s22,
    unsigned int* __restrict__ c2,
    int n_cells
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_cells) {
        s1[idx] = 0.0;
        s21[idx] = 0.0;
        c1[idx] = 0u;
        s2[idx] = 0.0;
        s22[idx] = 0.0;
        c2[idx] = 0u;
    }
}

__global__ void boresight_accumulate_3d(
    const float* __restrict__ x_world,
    const float* __restrict__ y_world,
    const float* __restrict__ x_along,
    const float* __restrict__ y_across,
    const float* __restrict__ z_orig,
    const float* __restrict__ heading_rad,
    int n_pts,
    float cr, float sr,
    float cp, float sp,
    float cy, float sy,
    float x_min,
    float y_min,
    float inv_cell,
    int nx,
    int ny,
    double* __restrict__ grid_sum,
    double* __restrict__ grid_sum2,
    unsigned int* __restrict__ grid_cnt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pts) return;

    float x_a = x_along[idx];
    float y_a = y_across[idx];
    float z = z_orig[idx];

    // R = R_yaw(dY) * R_pitch(dP) * R_roll(dR)
    float y1 = y_a * cr - z * sr;
    float z1 = y_a * sr + z * cr;
    float x1 = x_a;

    float x2 = x1 * cp + z1 * sp;
    float z2 = -x1 * sp + z1 * cp;
    float y2 = y1;

    float x3 = x2 * cy - y2 * sy;
    float y3 = x2 * sy + y2 * cy;
    float z3 = z2;

    float dx_v = x3 - x_a;
    float dy_v = y3 - y_a;

    float h = heading_rad[idx];
    float sh = sinf(h);
    float ch = cosf(h);

    float e_new = x_world[idx] + dx_v * sh + dy_v * ch;
    float n_new = y_world[idx] + dx_v * ch - dy_v * sh;

    int gx = (int)floorf((e_new - x_min) * inv_cell);
    int gy = (int)floorf((n_new - y_min) * inv_cell);
    if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
        int cell = gy * nx + gx;
        double zd = (double)z3;
        atomicAdd(&grid_sum[cell], zd);
        atomicAdd(&grid_sum2[cell], zd * zd);
        atomicAdd(&grid_cnt[cell], 1u);
    }
}

__global__ void boresight_reduce_overlap(
    const double* __restrict__ sum1,
    const double* __restrict__ sum2_1,
    const unsigned int* __restrict__ cnt1,
    const double* __restrict__ sum2,
    const double* __restrict__ sum2_2,
    const unsigned int* __restrict__ cnt2,
    int n_cells,
    double* __restrict__ out_stats // 3 doubles: [overlap_cells, sum_stddev_cm, sum_diff_sq_m2]
) {
    __shared__ double sh_cnt[256];
    __shared__ double sh_std[256];
    __shared__ double sh_dsq[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    double lc = 0.0;
    double ls = 0.0;
    double ld = 0.0;

    if (idx < n_cells) {
        unsigned int n1 = cnt1[idx];
        unsigned int n2 = cnt2[idx];
        if (n1 >= 3u && n2 >= 3u) {
            double dn1 = (double)n1;
            double dn2 = (double)n2;
            double m1 = sum1[idx] / dn1;
            double m2 = sum2[idx] / dn2;
            double diff = m1 - m2;
            double nt = dn1 + dn2;
            double st = sum1[idx] + sum2[idx];
            double s2t = sum2_1[idx] + sum2_2[idx];
            double mean = st / nt;
            double var = s2t / nt - mean * mean;
            if (var < 0.0) var = 0.0;
            lc = 1.0;
            ls = sqrt(var) * 100.0;
            ld = diff * diff;
        }
    }

    sh_cnt[tid] = lc;
    sh_std[tid] = ls;
    sh_dsq[tid] = ld;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_cnt[tid] += sh_cnt[tid + stride];
            sh_std[tid] += sh_std[tid + stride];
            sh_dsq[tid] += sh_dsq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0 && sh_cnt[0] > 0.0) {
        atomicAdd(&out_stats[0], sh_cnt[0]);
        atomicAdd(&out_stats[1], sh_std[0]);
        atomicAdd(&out_stats[2], sh_dsq[0]);
    }
}

}
