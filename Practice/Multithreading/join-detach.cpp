#include <iostream>
#include <thread>

void fn(int x){
    while(x--) std::cout<<"Vishesh"<<std::endl;

}

int main(){
    
    int x=100;

    std::thread t1(fn,x);
    std::cout<<"Thread created"<<std::endl; // this will execute as this is before the thread is joined 
    //if(t1.joinable())t1.join();
    // join makes it wait for the thread to complete before moving on to the next line of code
    // joinable checks if the thread is joinable or not

    t1.detach();
    // now this thread runs independently and main thread will not wait for it to complete. So the main thread will complete
    // and the program will terminate before the thread completes. So we cannot predict the order of execution of threads
    // when parent thread dies, then the child thread even if it is not completed will be terminated. 
    std::cout<<"T1 completed"<<std::endl;
    std:: this_thread::sleep_for(std::chrono::seconds(2));
    //return 0;

}