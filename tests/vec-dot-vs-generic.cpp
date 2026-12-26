#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define G(x) extern "C" void ggml_vec_dot_##x##_generic(int,float*,size_t,const void*,size_t,const void*,size_t,int);
#define L(M) M(q4_0_q8_0,Q4_0) M(q4_1_q8_1,Q4_1) M(q5_0_q8_0,Q5_0) M(q5_1_q8_1,Q5_1) M(q8_0_q8_0,Q8_0) M(q2_K_q8_K,Q2_K) M(q3_K_q8_K,Q3_K) M(q4_K_q8_K,Q4_K) M(q5_K_q8_K,Q5_K) M(q6_K_q8_K,Q6_K) M(iq2_xxs_q8_K,IQ2_XXS) M(iq2_xs_q8_K,IQ2_XS) M(iq2_s_q8_K,IQ2_S) M(iq3_xxs_q8_K,IQ3_XXS) M(iq3_s_q8_K,IQ3_S) M(iq1_s_q8_K,IQ1_S) M(iq4_nl_q8_0,IQ4_NL) M(iq4_xs_q8_K,IQ4_XS)
#define G2(a,b) G(a)
L(G2)
int main(){ ggml_cpu_init(); const int n=512; std::vector<float>a(n),b(n),im(n,1.f); srand(3); for(auto&x:a)x=rand()/(float)RAND_MAX-.5f; for(auto&x:b)x=rand()/(float)RAND_MAX-.4f;
 double ex=0,na=0,nb=0; for(int i=0;i<n;i++){ex+=a[i]*b[i];na+=a[i]*a[i];nb+=b[i]*b[i];}
#define T(f,ty) { std::vector<char> q(8192),r(8192); auto*tr=ggml_get_type_traits_cpu(GGML_TYPE_##ty); ggml_quantize_chunk(GGML_TYPE_##ty,a.data(),q.data(),0,1,n,im.data()); ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float(b.data(),r.data(),n); float s1,s2; tr->vec_dot(n,&s1,0,q.data(),0,r.data(),0,1); ggml_vec_dot_##f##_generic(n,&s2,0,q.data(),0,r.data(),0,1); printf("%-14s vsx %10f generic %10f exact %10f %s\n",#f,s1,s2,ex,std::fabs(s1-s2)<1e-3?"ok":"DIFF"); }
 L(T) }
