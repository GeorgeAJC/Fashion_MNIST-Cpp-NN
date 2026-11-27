#pragma once
#include <vector>
#include "layers.hpp"

struct Optimiser{
    virtual void step(const std::vector<Param*>& ps) = 0; //virtual interface for parameter updating function
    virtual ~Optimiser() {} //destructor
};

//
struct SGD : Optimiser{
    double learning_rate;
    double momentum;

    //constructor
    SGD(double lr, double m = 0.0)
        : learning_rate(lr), momentum(m) {}
    
        //step method to update trainable parameters
    void step(const std::vector<Param*>& ps) override{ //takes pointers to all parameters in the entire network
        for(std::size_t i = 0; i < ps.size(); ++i){
            Param* p = ps[i]; //store pointer to current parameter
            if(momentum > 0.0 && p->m.data.empty()){
                p->m = Matrix(p->value.rows, p->value.cols, 0.0); //create momentum velocity matrix
            }
            for(std::size_t j = 0; j < p->value.data.size(); ++j){
                //check if momentum is active
                if(momentum > 0.0){
                    p->m.data[j] = momentum * p->m.data[j] - learning_rate * p->grad.data[j]; //update velocity vector using momentum 
                    p->value.data[j] += p->m.data[j]; //accumulate velocity and update weight value
                }else{
                    p->value.data[j] -= learning_rate * p->grad.data[j]; //update weight value using gradient descent
                }
            }
        }
    }
};

//Adam optimiser
struct Adam : Optimiser {
    double learning_rate;
    double b1;
    double b2;
    double eps;
    long t;

    Adam(double learning_rate = 1e-3, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8)
        : learning_rate(learning_rate), b1(b1), b2(b2), eps(eps), t(0) {}

    void step(const std::vector<Param*>& ps) override {
        ++t;
        const double c1 = 1.0 - std::pow(b1, static_cast<double>(t));
        const double c2 = 1.0 - std::pow(b2, static_cast<double>(t));

        for(std::size_t k = 0; k < ps.size(); ++k){
            Param* p = ps[k];
            if(p ->m.data.empty()){
                p->m = Matrix(p->value.rows, p->value.cols, 0.0);
                p->v = Matrix(p->value.rows, p->value.cols, 0.0);
            }
            for(std::size_t i = 0; i < p->value.data.size(); ++i){
                const double g = p->grad.data[i];
                p->m.data[i] = b1 * p->m.data[i] + (1.0 - b1) * g;
                p->v.data[i] = b2 * p->v.data[i] + (1.0 - b2) * g * g;
                const double mh = p->m.data[i] / c1;
                const double vh = p->v.data[i] / c2;
                p->value.data[i] -= learning_rate * mh / (std::sqrt(vh) + eps);
            }
        }
    }
};