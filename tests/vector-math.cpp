#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu/vec.h"
#include <cstdio>
#include <vector>
#include <cmath>
static std::vector<float> run(ggml_tensor*(*f)(ggml_context*,ggml_tensor*,ggml_tensor*),int nt){
 ggml_init_params p={64<<20,0,false}; auto*c=ggml_init(p); auto*a=ggml_new_tensor_3d(c,GGML_TYPE_F32,130,4,9); auto*b=ggml_dup_tensor(c,a);
 srand(1); for(int i=0;i<130*36;i++){((float*)a->data)[i]=rand()*20.f/RAND_MAX-10; ((float*)b->data)[i]=rand()*20.f/RAND_MAX-10;}
 auto*r=f(c,a,b); auto*g=ggml_new_graph(c); ggml_build_forward_expand(g,r); ggml_graph_compute_with_ctx(c,g,nt);
 std::vector<float> v((float*)r->data,(float*)r->data+ggml_nelements(r)); v.insert(v.end(),(float*)a->data,(float*)a->data+130*36); v.insert(v.end(),(float*)b->data,(float*)b->data+130*36); ggml_free(c); return v;}
int main(){ std::vector<float> x,y; for(float t=-120;t<=100;t+=0.037f)x.push_back(t); x.push_back(-INFINITY);x.push_back(INFINITY); while(x.size()%4)x.push_back(0); int n=x.size(); y.resize(n);
 double e=0; for(int i=0;i<n;i+=4){vec_xst(ggml_v_expf(vec_xl(0,&x[i])),0,&y[i]);} for(int i=0;i<n;i++){float r=expf(x[i]); if(r>1.2e-38f&&std::isfinite(r))e=std::fmax(e,std::fabs(y[i]-r)/r); else if(!(y[i]==r||std::fabs(y[i]-r)<1e-37)){printf("edge %g %g %g\n",x[i],y[i],r);}}
 printf("exp rel err %g\n",e);
 ggml_vec_silu_f32(n-3,y.data(),x.data()); e=0; for(int i=0;i<n-4;i++){float r=x[i]/(1+expf(-x[i])); if(std::isfinite(r))e=std::fmax(e,std::fabs(y[i]-r));} printf("silu err %g\n",e);
 std::vector<float> z(103); for(int i=0;i<103;i++)z[i]=i*0.1f; double s=ggml_vec_soft_max_f32(103,y.data(),z.data(),10.2f),s2=0; e=0; for(int i=0;i<103;i++){float r=expf(z[i]-10.2f); s2+=r; e=std::fmax(e,std::fabs(r-y[i]));} printf("softmax %g sum %g\n",e,s-s2);
 for(int nt:{1,3,7}){ auto r=run([](ggml_context*c,ggml_tensor*a,ggml_tensor*b){return ggml_dsv4_hc_pre_gated(c,a,b,0.25f);},nt); const float*a=r.data()+130*9,*b=a+130*36; e=0; for(int t=0;t<9;t++)for(int i=0;i<130;i++){double q=0;for(int h=0;h<4;h++){int k=i+130*(h+4*t);q+=a[k]/(1+std::exp(-(double)b[k]));} e=std::fmax(e,std::fabs(q*.25-r[i+130*t]));} printf("hc_pre nt%d err %g\n",nt,e);
  r=run([](ggml_context*c,ggml_tensor*a,ggml_tensor*){return ggml_rms_norm(c,a,1e-6f);},nt); a=r.data()+130*36; e=0; for(int k=0;k<36;k++){double q=0;for(int i=0;i<130;i++)q+=a[k*130+i]*(double)a[k*130+i]; double sc=1/std::sqrt(q/130+1e-6); for(int i=0;i<130;i++)e=std::fmax(e,std::fabs(a[k*130+i]*sc-r[k*130+i]));} printf("rms nt%d err %g\n",nt,e);}
}
