from torch import linspace, sin, cos, ones_like, stack, rand, randn, tensor, cat, ones, zeros, sign, randperm, normal
from torch.nn.functional import relu, tanh, sigmoid, binary_cross_entropy_with_logits
import math
from matplotlib import pyplot as plt

N = 400               # numero total de amostras do dataset
NOISE = 15.           # intensidade do ruido de coleta no dataset
SPLIT_RATIO = 0.5     # porcentagem de dados usados no dataset de treino
BATCH_SIZE = 10       # tamanho do batch usado durante o treinamento
LEARNING_RATE = 0.01  # taxa de aprendizado

def genSpiral(delta_t, label):
    r = 5*linspace(0., 1., N//2+1)[:N//2]
    t = 0.7*r*math.pi + delta_t
    x0 = r*sin(t)
    x1 = r*cos(t)
    y = label*ones_like(x0)
    x = stack((x0, x1), -1)
    sampled_noise = (NOISE/70.)*(2*rand(N//2, 2) - 1.)
    x += sampled_noise
    return x, y

class SpiralDataset:
    def __init__(self):
        xp, yp = genSpiral(0, 1) # positive samples
        xn, yn = genSpiral(math.pi, -1) # negative samples
        self.X = cat((xp, xn))
        self.Y = cat((yp, yn))

dataset = SpiralDataset()

plt.figure(figsize=(6, 6))
plt.scatter(dataset.X[:, 0], dataset.X[:, 1], c=dataset.Y, cmap="bwr", edgecolors="k")
plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Spiral Dataset")
plt.show()

def train_test_split(dataset):
    indices = randperm(len(dataset.X))

    train_size = int(SPLIT_RATIO * len(dataset.X))

    train_indices = indices[:train_size]
    test_indices = indices[train_size:]

    X_train, Y_train = dataset.X[train_indices], dataset.Y[train_indices]
    X_test, Y_test = dataset.X[test_indices], dataset.Y[test_indices]

    return (X_train, Y_train), (X_test, Y_test)

class Model:
    def __init__(self, hidden_layers):
        self.weights = []
        self.biases = []
        input_size = 2


        for hidden_size in hidden_layers:

            w = normal(zeros(input_size, hidden_size),
                      ones(input_size, hidden_size) * (2./input_size)**0.5)
            b = zeros(hidden_size)
            self.weights.append(w)
            self.biases.append(b)
            input_size = hidden_size


        w = normal(zeros(input_size, 1),
                  ones(input_size, 1) * (2./input_size)**0.5)
        b = zeros(1)
        self.weights.append(w)
        self.biases.append(b)


        self.params = []
        self.grads = []
        for i in range(len(self.weights)):
            self.params.extend([self.weights[i], self.biases[i]])

            self.grads.append(zeros(self.weights[i].shape))
            self.grads.append(zeros(self.biases[i].shape))

    def inference(self, inp):
        x = inp
        for i in range(len(self.weights)-1):
            x = x @ self.weights[i] + self.biases[i]
            x = relu(x)
        x = x @ self.weights[-1] + self.biases[-1]
        return x.squeeze()

    def update(self, X_batch, Y_batch):

        activations = [X_batch]
        for i in range(len(self.weights)-1):
            z = activations[-1] @ self.weights[i] + self.biases[i]
            a = relu(z)
            activations.append(a)


        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        y_pred = logits.squeeze()


        loss = binary_cross_entropy_with_logits(y_pred, Y_batch.float())


        grad_output = sigmoid(y_pred) - (Y_batch.float() + 1)/2


        for i in range(len(self.grads)):
            self.grads[i] = zeros(self.params[i].shape)


        self.grads[-2] = activations[-1].t() @ grad_output.unsqueeze(1) / len(X_batch)
        self.grads[-1] = grad_output.mean()

        grad_hidden = grad_output.unsqueeze(1) @ self.weights[-1].t()
        grad_hidden[activations[-1] <= 0] = 0


        for i in range(len(self.weights)-2, -1, -1):
            self.grads[2*i] = activations[i].t() @ grad_hidden / len(X_batch)
            self.grads[2*i+1] = grad_hidden.mean(0)

            if i > 0:
                grad_hidden = grad_hidden @ self.weights[i].t()
                grad_hidden[activations[i] <= 0] = 0


        for i in range(len(self.params)):
            self.params[i] -= LEARNING_RATE * self.grads[i]

        return loss.item()

def train_loop(model, X_train, Y_train, X_test, Y_test, num_epochs=100):
    train_losses = []
    test_losses = []

    for epoch in range(num_epochs):

        indices = randperm(len(X_train))
        X_train = X_train[indices]
        Y_train = Y_train[indices]

        epoch_train_loss = 0
        num_batches = 0


        for i in range(0, len(X_train), BATCH_SIZE):
            X_batch = X_train[i:i+BATCH_SIZE]
            Y_batch = Y_train[i:i+BATCH_SIZE]


            batch_loss = model.update(X_batch, Y_batch)
            epoch_train_loss += batch_loss
            num_batches += 1


        avg_train_loss = epoch_train_loss / num_batches
        train_losses.append(avg_train_loss)


        test_logits = model.inference(X_test)
        test_loss = binary_cross_entropy_with_logits(test_logits, Y_test.float()).item()
        test_losses.append(test_loss)


        if epoch % 10 == 0:
            print(f'Epoch {epoch:3d} | Train Loss: {avg_train_loss:.4f} | Test Loss: {test_loss:.4f}')



    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(test_losses, label='Test Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.show()

    return train_losses, test_losses

model = Model([4, 2, 4, 2])
(X_train, Y_train), (X_test, Y_test) = train_test_split(dataset)
train_losses, test_losses = train_loop(model, X_train, Y_train, X_test, Y_test, num_epochs=500)