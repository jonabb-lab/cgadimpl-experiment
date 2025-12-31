#include "ad/ag_all.hpp"
#include "device/DeviceCore.h"
#include <cassert>
#include <chrono>
#include <iostream>

using namespace ag;
using namespace OwnTensor;

// Use the exact same SimpleMLP you provided, as it's correct.
class SimpleMLP : public nn::Module {
public:
    SimpleMLP(int in, int hidden, int out, Device dev) {
        layers_.push_back(new nn::Linear(in, hidden, dev));
        layers_.push_back(new nn::ReLU());
        layers_.push_back(new nn::Linear(hidden, out, dev));
        for (auto* mod : layers_) {
            for (auto& p : mod->parameters()) {
                params_.push_back(p);
            }
        }
    }
    using ag::nn::Module::operator();

    Value operator()(Value x) override {
        for (auto* layer : layers_) {
            x = (*layer)(x);
        }
        return x;
    }
private:
    std::vector<Module*> layers_;
};

int main() {
    // Check if CUDA is available on the system
    OwnTensor::DeviceIndex device(OwnTensor::Device::CPU);
    if (OwnTensor::device::cuda_available())
    {
        std::cout << "CUDA is available! Training on GPU." << std::endl;
        device = OwnTensor::DeviceIndex(OwnTensor::Device::CUDA, 0);       
    } else {
        std::cout << "CUDA is not available. Training on CPU." << std::endl;
    }

    SimpleMLP model(10, 50, 1, device.device);
    model.to(device.device);

    Tensor input = Tensor::randn(Shape{{64, 10}}, TensorOptions().with_req_grad(true).with_device(device));
    Tensor target = Tensor::randn(Shape{{64, 1}}, TensorOptions().with_req_grad(true).with_device(device));

    // Warmup
    for (int i = 0; i < 5; ++i)
    {
        Value y_warmup = model(input);
        Value loss = ag::mse_loss(y_warmup, ag::make_tensor(target));
        zero_grad(loss);
        backward(loss);
    }

    // Benckmark
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        Value output = model(input);
        Value loss = ag::mse_loss(output, ag::make_tensor(target));
        zero_grad(loss);
        backward(loss);
        if (device.is_cuda()) {
            cudaDeviceSynchronize();
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> el = end - start;

    std::cout << "Backward pass benchmark completed." << std::endl;
    std::cout << "Time elapsed for 100 iterations: " << el.count() << " seconds." << std::endl;
    std::cout << "Average time per iteration: " << el.count() / 100.0 << " seconds." << std::endl;

    return 0;
}