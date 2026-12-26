// writes results of the changed ops to a file, or compares with one: thr out.bin | thr -c ref.bin
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
static uint32_t st=1; static float rnd(){st=st*1664525u+1013904223u;return (st>>8)/(float)(1<<24)*2-1;}
static void fill(ggml_tensor*t){ if(t->type==GGML_TYPE_F32){float*f=(float*)t->data;for(int64_t i=0;i<ggml_nelements(t);i++)f[i]=rnd();} else {std::vector<float>v(ggml_nelements(t));for(auto&x:v)x=rnd();ggml_quantize_chunk(t->type,v.data(),t->data,0,ggml_nrows(t),t->ne[0],nullptr);} }
int main(int c,char**v){ bool cmp=c>2; FILE*f=fopen(v[c-1],cmp?"rb":"wb"); int bad=0;
 const char*only=getenv("ONLY"); int threads[]={1,3,8,17,24,40};
 auto run=[&](const std::string&name,auto build){ std::vector<float> first;
  if(only&&name.compare(0,strlen(only),only))return; for(int nt:threads){ if(!cmp&&nt!=1)continue; st=7; ggml_init_params ip={(size_t)300<<20,nullptr,false}; ggml_context*x=ggml_init(ip);
   ggml_tensor*r=build(x); ggml_cgraph*g=ggml_new_graph_custom(x,4096,false); ggml_build_forward_expand(g,r); ggml_graph_compute_with_ctx(x,g,nt);
   std::vector<float> o((float*)r->data,(float*)r->data+ggml_nelements(r));
   if(!cmp){fwrite(o.data(),4,o.size(),f);} else { if(first.empty()){first.resize(o.size()); if(fread(first.data(),4,first.size(),f)!=first.size())exit(3);}
     double e=0,m=0; for(size_t i=0;i<o.size();i++){ if(!(std::fabs(o[i])<1e30)){e=1e9;break;} e=fmax(e,fabs(o[i]-first[i])); m=fmax(m,fabs(first[i]));} bool ok=e<=(!name.compare(0,9,"rows q8_0")?3e-3:!name.compare(0,6,"grid q")?1e-3:2e-4)*m&&m>0; // grid: the old version computed the last rows of Q8_0 with integers, now they are rounded to FP16 like the others. with Q8_0 keys the row by row path quantizes the query, the tiles do not
     bad+=!ok; printf("%s %s nt=%d err=%.2e max=%.2f\n",ok?"PASS":"FAIL",name.c_str(),nt,e,m);} ggml_free(x);} };
 for(int H:{1,3,32}) for(int S:{128,20}) for(int K:{1,3}) for(int B:{1,2}) for(int kda:{0,1}) for(ggml_type T:{GGML_TYPE_F32,GGML_TYPE_BF16})
  run("gdn H"+std::to_string(H)+" S"+std::to_string(S)+" K"+std::to_string(K)+" B"+std::to_string(B)+" kda"+std::to_string(kda)+" "+ggml_type_name(T),[&](ggml_context*x){int n=5; auto t4=[&](ggml_type t,int a,int b,int c,int d){auto*r=ggml_new_tensor_4d(x,t,a,b,c,d); fill(r); return r;};
   auto*q=t4(T,S,H,n,B),*k=t4(T,S,H,n,B),*vv=t4(T,S,H,n,B),*g=t4(GGML_TYPE_F32,kda?S:1,H,n,B),*b=t4(GGML_TYPE_F32,1,H,n,B),*s=t4(GGML_TYPE_F32,S,S,H,B);
   return ggml_gated_delta_net(x,q,k,vv,g,b,s,K);});
 for(auto d:std::vector<std::vector<int>>{{2048,256,64},{256,40,33},{136,100,17},{512,129,8},{512,16,300},{64,7,5},{256,512,1}})
  run("mm f32 "+std::to_string(d[0])+"x"+std::to_string(d[1])+"x"+std::to_string(d[2]),[&](ggml_context*x){auto*a=ggml_new_tensor_2d(x,GGML_TYPE_F32,d[0],d[1]),*b=ggml_new_tensor_2d(x,GGML_TYPE_F32,d[0],d[2]);fill(a);fill(b);return ggml_mul_mat(x,a,b);});
 for(ggml_type T:{GGML_TYPE_Q8_0,GGML_TYPE_BF16,GGML_TYPE_Q4_K,GGML_TYPE_F16}) for(int n:{1,7,40})
  run(std::string("mm ")+ggml_type_name(T)+" n"+std::to_string(n),[&](ggml_context*x){auto*a=ggml_new_tensor_2d(x,T,512,96);auto*b=ggml_new_tensor_3d(x,GGML_TYPE_F32,512,n,3);fill(a);fill(b);return ggml_mul_mat(x,a,b);});
 for(ggml_type T:{GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_BF16}) for(int n:{2,90})
  run(std::string("mmid ")+ggml_type_name(T)+" n"+std::to_string(n),[&](ggml_context*x){int E=6,U=2;auto*a=ggml_new_tensor_3d(x,T,512,96,E);auto*b=ggml_new_tensor_3d(x,GGML_TYPE_F32,512,1,n);auto*id=ggml_new_tensor_2d(x,GGML_TYPE_I32,U,n);fill(a);fill(b);for(int i=0;i<n;i++){((int*)id->data)[2*i]=i%4?1:i%E;((int*)id->data)[2*i+1]=(i%4?3:(i+2)%E);if(((int*)id->data)[2*i]==((int*)id->data)[2*i+1])((int*)id->data)[2*i+1]=5;}return ggml_mul_mat_id(x,a,b,id);});
 for(ggml_type T:{GGML_TYPE_F16,GGML_TYPE_F32,GGML_TYPE_Q8_0}) for(int N:{64,128,150,300}) for(int mk:{0,1,2}) for(int KVH:{1,2}) {
  run(std::string("fa ")+ggml_type_name(T)+" N"+std::to_string(N)+" mask"+std::to_string(mk)+" kvh"+std::to_string(KVH),[&](ggml_context*x){int D=N==150?96:256,H=8,KV=N+77;auto*q=ggml_new_tensor_4d(x,GGML_TYPE_F32,D,N,H,1);auto*k=ggml_new_tensor_4d(x,T,D,KV,KVH,1),*vv=ggml_new_tensor_4d(x,T,D,KV,KVH,1);fill(q);fill(k);fill(vv);
   ggml_tensor*m=nullptr; if(mk){m=ggml_new_tensor_2d(x,GGML_TYPE_F16,KV,N);auto*p=(ggml_fp16_t*)m->data;for(int i=0;i<N;i++)for(int j=0;j<KV;j++)p[(size_t)i*KV+j]=ggml_fp32_to_fp16(j>i+77?-INFINITY:(mk==2?-0.01f*((i+j)%50):0.f));}
   return ggml_flash_attn_ext(x,q,k,vv,m,1.0f/sqrtf(D),mk==2?8.0f:0.0f,0.0f);}); }
 for(ggml_type T:{GGML_TYPE_F16,GGML_TYPE_Q8_0}) for(int G:{1,3,8}) for(int NG:{7,64}) for(int KVH:{1,2,8}) for(int mk:{0,1})
  run(std::string("rows ")+ggml_type_name(T)+" G"+std::to_string(G)+" NG"+std::to_string(NG)+" kvh"+std::to_string(KVH)+" alibi"+std::to_string(mk),[&](ggml_context*x){int D=128,H=16,KV=500,R=300; auto*q=ggml_new_tensor_4d(x,GGML_TYPE_F32,D,G,H,NG);auto*k=ggml_new_tensor_4d(x,T,D,KV,KVH,1),*vv=ggml_new_tensor_4d(x,T,D,KV,KVH,1);fill(q);fill(k);fill(vv);
   auto*rw=ggml_new_tensor_2d(x,GGML_TYPE_I32,R,NG); auto*m=ggml_new_tensor_4d(x,GGML_TYPE_F16,R,G,1,NG); auto*rp=(int32_t*)rw->data; auto*p=(ggml_fp16_t*)m->data;
   for(int g=0;g<NG;g++){int live=100+g*2; for(int i=0;i<R;i++){rp[g*R+i]=i<live?(i*7+g*13)%KV:-1; for(int b=0;b<G;b++)p[((size_t)g*G+b)*R+i]=ggml_fp32_to_fp16(i<live&&(i/4+b)%3?0.f:-INFINITY);}}
   return ggml_flash_attn_ext_rows(x,q,k,vv,m,rw,1.0f/sqrtf(D),mk?8.0f:0.0f,0.0f);});
 for(int n:{1,63,200}) for(int D:{16,100,1000}) for(int B:{1,3}) for(ggml_type T:{GGML_TYPE_F32,GGML_TYPE_BF16})
  run(std::string("ssmconv ")+ggml_type_name(T)+" n"+std::to_string(n)+" D"+std::to_string(D)+" B"+std::to_string(B),[&](ggml_context*x){auto*s=ggml_new_tensor_3d(x,T,3+n,D,B);auto*c=ggml_new_tensor_2d(x,GGML_TYPE_F32,4,D);fill(s);fill(c);auto*r=ggml_ssm_conv(x,s,c);return T==GGML_TYPE_F32?r:ggml_cast(x,r,GGML_TYPE_F32);});
 for(int t:{0,1}) run(std::string("cvt")+std::to_string(t),[&](ggml_context*x){auto*a=ggml_new_tensor_1d(x,GGML_TYPE_F32,65536);for(int i=0;i<65536;i++){float v=ggml_fp16_to_fp32((ggml_fp16_t)i);((float*)a->data)[i]=std::isfinite(v)?v*(t?1.0001f:1.f):0.f;}return ggml_cast(x,ggml_cast(x,a,GGML_TYPE_F16),GGML_TYPE_F32);});
 for(int n:{16,37,130}) for(int H:{1,3,32}) for(int S:{32,128}) for(int K:{1,3}) for(ggml_type T:{GGML_TYPE_F32,GGML_TYPE_BF16})
  run("gdnblk n"+std::to_string(n)+" H"+std::to_string(H)+" S"+std::to_string(S)+" K"+std::to_string(K)+" "+ggml_type_name(T),[&](ggml_context*x){int B=H==3?2:1; auto t4=[&](ggml_type t,int a,int b,int c,int d){auto*r=ggml_new_tensor_4d(x,t,a,b,c,d); fill(r); return r;};
   auto*q=t4(T,S,H,n,B),*k=ggml_new_tensor_4d(x,GGML_TYPE_F32,S,H,n,B),*vv=t4(T,S,H,n,B),*g=t4(GGML_TYPE_F32,1,H,n,B),*b=t4(GGML_TYPE_F32,1,H,n,B),*s=t4(GGML_TYPE_F32,S,S,H,B); fill(k);
   float*kf=(float*)k->data; for(int64_t i=0;i<ggml_nelements(k);i++)kf[i]*=1.7f/sqrtf(S); for(int64_t i=0;i<ggml_nelements(g);i++){((float*)g->data)[i]=-0.3f*fabsf(((float*)g->data)[i]);((float*)b->data)[i]=fabsf(((float*)b->data)[i]);}
   if(T!=GGML_TYPE_F32)k=ggml_cast(x,k,T);
   return ggml_gated_delta_net(x,q,k,vv,g,b,s,K);});
 run("sigmoid",[&](ggml_context*x){auto*a=ggml_new_tensor_2d(x,GGML_TYPE_F32,4099,40);fill(a);float*f=(float*)a->data;for(int64_t i=0;i<ggml_nelements(a);i++)f[i]*=100;return ggml_sigmoid(x,a);});
 for(ggml_type T:{GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,GGML_TYPE_BF16,GGML_TYPE_F16,GGML_TYPE_F32}) for(auto d:std::vector<std::vector<int>>{{1088,260,72},{64,17,8},{96,31,65},{512,16,200},{256,300,130},{64,1000,256},{2048,129,24}})
  run(std::string("grid ")+ggml_type_name(T)+" "+std::to_string(d[0])+"x"+std::to_string(d[1])+"x"+std::to_string(d[2]),[&](ggml_context*x){auto*a=ggml_new_tensor_2d(x,T,d[0],d[1]),*b=ggml_new_tensor_2d(x,GGML_TYPE_F32,d[0],d[2]);fill(a);fill(b);return ggml_mul_mat(x,a,b);});
 for(int n:{40,190,400,401}) for(int M:{96,300}) for(int E:{2,3})
  run("mmidn n"+std::to_string(n)+" M"+std::to_string(M)+" E"+std::to_string(E),[&](ggml_context*x){int U=2;auto*a=ggml_new_tensor_3d(x,GGML_TYPE_Q8_0,544,M,E);auto*b=ggml_new_tensor_3d(x,GGML_TYPE_F32,544,1,n);auto*id=ggml_new_tensor_2d(x,GGML_TYPE_I32,U,n);fill(a);fill(b);
   for(int i=0;i<n;i++){((int32_t*)id->data)[2*i]=i%7==0?1:0;((int32_t*)id->data)[2*i+1]=E-1-(i%7==0&&E==2);} return ggml_mul_mat_id(x,a,b,id);});
 for(int fuse:{0,1}) for(auto d:std::vector<std::vector<int>>{{128,1,1,1},{128,32,50,1},{2048,4,33,2},{7,5,3,2}})
  run("rmsn "+std::to_string(fuse)+" "+std::to_string(d[0])+"x"+std::to_string(d[1])+"x"+std::to_string(d[2])+"x"+std::to_string(d[3]),[&](ggml_context*x){auto*a=ggml_new_tensor_4d(x,GGML_TYPE_F32,d[0],d[1],d[2],d[3]);fill(a);auto*r=ggml_rms_norm(x,a,1e-6f);
   if(fuse){auto*w=ggml_new_tensor_1d(x,GGML_TYPE_F32,d[0]);fill(w);r=ggml_mul(x,r,w);}return r;});
 run("small ops",[&](ggml_context*x){auto*w=ggml_new_tensor_2d(x,GGML_TYPE_F32,256,256);auto*c=ggml_new_tensor_2d(x,GGML_TYPE_F32,256,4);fill(w);fill(c);
  for(int i=0;i<40;i++){auto*h=ggml_mul(x,ggml_rms_norm(x,c,1e-6f),ggml_sigmoid(x,c)); h=ggml_scale(x,ggml_cont(x,h),0.7f); auto*m=ggml_mul_mat(x,w,h); m=ggml_silu(x,ggml_scale(x,m,0.05f)); c=ggml_add(x,c,ggml_soft_max(x,m)); c=ggml_add(x,c,ggml_concat(x,ggml_view_2d(x,m,256,2,m->nb[1],0),ggml_view_2d(x,m,256,2,m->nb[1],m->nb[1]*2),1));} return c;});
 printf("%s\n",bad?"SOME FAILED":"ALL OK"); return bad!=0; }
