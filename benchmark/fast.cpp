// Same torch CPU FP32 kernels, initialization by Python, MSE backward and Adam.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <cmath>
#include <cstdint>
using at::Tensor;
struct State {
 Tensor x,y,p,m,v,grad;
 int n,d,step=0;
 Tensor W[6],b[6],gw[6],gb[6],orig[6],origb[6];
 State(int n_,int d_,float* px,float* py,float* pp,int size) : n(n_),d(d_) {
  auto f=at::TensorOptions().dtype(at::kFloat);
  x=at::from_blob(px,{n,d},f);y=at::from_blob(py,{n,6},f);
  p=at::from_blob(pp,{size},f);m=at::zeros_like(p);v=at::zeros_like(p);grad=at::zeros_like(p);
  int dims[]={d,20,20,1,20,20,6};int pos=0;
  for (int j=0;j<6;j++){
   int a=dims[j],h=dims[j+1];
   W[j]=p.narrow(0,pos,h*a).view({h,a});gw[j]=grad.narrow(0,pos,h*a).view({h,a});pos+=h*a;
   b[j]=p.narrow(0,pos,h);gb[j]=grad.narrow(0,pos,h);pos+=h;
  }
  TORCH_CHECK(pos==size);
  for(int j=0;j<6;++j){
   orig[j]=W[j];origb[j]=b[j];W[j]=orig[j].clone();b[j]=origb[j].clone();
  }
 }
 void update(Tensor inp,const Tensor &target) {
  Tensor t[7];t[0]=inp;
  for(int i=0;i<6;++i){
   t[i+1]=at::addmm(b[i],t[i],W[i].t());
   if (i!=2 && i!=5)t[i+1].relu_();
  }
  Tensor dy=at::mse_loss_backward(at::ones({},target.options()),t[6],target,at::Reduction::Mean);
  for(int j=5;j>=0;--j){
   if (j!=2 && j!=5) dy=at::threshold_backward(dy,t[j+1],0);
   gw[j].copy_(dy.t().mm(t[j]));
   gb[j].copy_(dy.sum(0));
   if(j) dy=dy.mm(W[j]);
  }
  ++step;
  m.lerp_(grad,1.-.9);
  v.mul_(.999).addcmul_(grad,grad,1.-.999);
  Tensor denom=v.sqrt().div_(std::pow(1.-std::pow(.999,step),.5)).add_(1e-8);
  p.addcdiv_(m,denom,-.001/(1.-std::pow(.9,step)));
  for(int j=0;j<6;++j){W[j].copy_(orig[j]);b[j].copy_(origb[j]);}
 }
};
extern "C" State* make_state(int n,int d,float* x,float* y,float* p,int sz){
 return new State(n,d,x,y,p,sz);
}
extern "C" void free_state(State* s){delete s;}
extern "C" void advance(State* s, int64_t* ids, int epochs){
 at::NoGradGuard g;
 int n=s->n,k=(n+511)/512,base=n/k,extra=n%k;
 auto ind=at::from_blob(ids,{n*epochs},at::TensorOptions().dtype(at::kLong));
 int pos=0;
 for(int j=0;j<epochs;j++)for(int b=0;b<k;++b){
  int num=base+(b<extra);
  auto batch=ind.narrow(0,pos,num);pos+=num;
  s->update(s->x.index_select(0,batch),s->y.index_select(0,batch));
 }
}
