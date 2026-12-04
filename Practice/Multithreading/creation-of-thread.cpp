#include <iostream>
#include <thread>
//#include <bits/stdc++.h>
#include <chrono>

int even(int x){
    int ans=0;
    for(int i=1;i<x;i++){
        if(i%2==0){
            ans+=i;
        }
    }
    return ans;
}
int odd(int x){
    int ans=0;
    for(int i=1;i<x;i++){
        if(i%2!=0){
            ans+=i;
        }
    }
    return ans;
}
int main(){
    
    int x;
    std::cout<<"Enter the number: ";
    std::cin>>x;
    auto start=std::chrono::high_resolution_clock::now();
    // std::thread t1(even,x);
    // std::thread t2(odd,x);
    // t1.join();
    // t2.join();
    even(x);
    odd(x);
    auto end=std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration=end-start;
    std::cout<<"Time taken: "<<duration.count()<<" seconds"<<std::endl;
}