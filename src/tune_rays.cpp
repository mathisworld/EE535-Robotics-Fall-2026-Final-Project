// Exact 2-D segment intersections. The static tree only prunes disjoint boxes.
#if defined(_WIN32)
#define EE535_EXPORT __declspec(dllexport)
#else
#define EE535_EXPORT __attribute__((visibility("default")))
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
struct Edge { double x,y,dx,dy; };
struct Box { double lo[2],hi[2]; int first,end,left,right; };
static std::vector<Edge> edges;
static std::vector<Box> tree;
static int build(int first,int end) {
    Box b={{1e30,1e30},{-1e30,-1e30},first,end,-1,-1};
    for(int i=first;i<end;++i){
        Edge e=edges[i];
        double a[2]={e.x,e.y}, v[2]={e.dx,e.dy};
        for(int k=0;k<2;++k){
            b.lo[k]=std::min(b.lo[k],std::min(a[k],a[k]+v[k])-1e-10);
            b.hi[k]=std::max(b.hi[k],std::max(a[k],a[k]+v[k])+1e-10);
        }
    }
    int node=(int)tree.size(); tree.push_back(b);
    if(end-first>6){
        bool x=b.hi[0]-b.lo[0]>b.hi[1]-b.lo[1];
        int mid=(first+end)/2;
        std::nth_element(edges.begin()+first,edges.begin()+mid,edges.begin()+end,[x](Edge a,Edge c){
            return x ? 2*a.x+a.dx<2*c.x+c.dx : 2*a.y+a.dy<2*c.y+c.dy;
        });
        int left=build(first,mid),right=build(mid,end);
        tree[node].left=left; tree[node].right=right;
    }
    return node;
}
extern "C" EE535_EXPORT void setup(const double* p,int n){
    tree.clear(); edges.clear();
    for(int i=0;i<n;++i,p+=4) edges.push_back({p[0],p[1],p[2],p[3]});
    build(0,n);
}
static void visit(int node,double x,double y,double dx,double dy,double &best){
    const Box& b=tree[node];
    double near=0,far=best, origin[2]={x,y}, dir[2]={dx,dy};
    for(int k=0;k<2;++k){
        if(dir[k]==0){
            if(origin[k]<b.lo[k] || origin[k]>b.hi[k]) return;
        }else{
            double a=(b.lo[k]-origin[k])/dir[k],c=(b.hi[k]-origin[k])/dir[k];
            near=std::max(near,std::min(a,c)); far=std::min(far,std::max(a,c));
            if(far<near) return;
        }
    }
    if(b.left>=0){
        visit(b.left,x,y,dx,dy,best); visit(b.right,x,y,dx,dy,best); return;
    }
    for(int i=b.first;i<b.end;++i){
        Edge e=edges[i];
        double den=dx*e.dy-dy*e.dx;
        if(std::abs(den)<=1e-10) continue;
        double ax=e.x-x,ay=e.y-y,t=(ax*e.dy-ay*e.dx)/den,u=(ax*dy-ay*dx)/den;
        if(t>0 && t<best && u>=0 && u<=1) best=t;
    }
}
extern "C" EE535_EXPORT void cast(const double* origins,const double* dx,const double* dy,
                                          int n,int m,double range,double* out){
    for(int i=0;i<n;++i) for(int j=0;j<m;++j){
        int k=i*m+j;
        double best=std::nextafter(range,std::numeric_limits<double>::infinity());
        visit(0,origins[2*i],origins[2*i+1],dx[k],dy[k],best);
        out[k]=best<=range?best:std::numeric_limits<double>::infinity();
    }
}
