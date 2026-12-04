#include <iostream>
#include <thread>
#include <mutex>
std :: mutex m;
void fn(int &x){
    m.lock();
    x++;
    m.unlock();
}

int main(){

    int x=0;
    std ::thread t1(fn,std::ref(x));
    std ::thread t2(fn,std::ref(x));
    std ::thread t3(fn,std::ref(x));
    std ::thread t4(fn,std::ref(x));
    std ::thread t5(fn,std::ref(x));
    std ::thread t6(fn,std::ref(x));
    std ::thread t7(fn,std::ref(x));
    std ::thread t8(fn,std::ref(x));
    std ::thread t9(fn,std::ref(x));
    std ::thread t10(fn,std::ref(x));
    std ::thread t11(fn,std::ref(x));
    std ::thread t12(fn,std::ref(x));
    t1.join();
    t2.join();
    t3.join();
    t4.join();
    t5.join();
    t6.join();
    t7.join();
    t8.join();
    t9.join();
    t10.join();
    t11.join();
    t12.join();
    std:: cout<<"Value of x: "<<x<<std::endl;
}