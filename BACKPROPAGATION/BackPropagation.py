import numpy

# =========================================
#            funções auxiliares
# =========================================

def sigmoide(x):
    return 1/ (1 + numpy.exp(-x))

def derivada_sigmoide(x):
    return x * (1 - x)

def erro(y_v, y_p):
    return numpy.mean((y_v - y_p) ** 2)

# =========================================
#             entradas 7 (neurônios)
# =========================================

entrada = numpy.array([
    [1,1,1,1,1,1,0],
    [0,1,1,0,0,0,0],
    [1,1,0,1,1,0,1],
    [1,1,1,1,0,0,1],  
    [0,1,1,0,0,1,1],  
    [1,0,1,1,0,1,1],  
    [1,0,1,1,1,1,1],  
    [1,1,1,0,0,0,0],  
    [1,1,1,1,1,1,1],  
    [1,1,1,1,0,1,1],  
])

# =========================================
#       saida 4 (neurônios / one-hot)
# =========================================

saidas = numpy.array([
    [0,0,0,0],
    [0,0,0,1],
    [0,0,1,0],
    [0,0,1,1],
    [0,1,0,0],
    [0,1,0,1],
    [0,1,1,0],
    [0,1,1,1],
    [1,0,0,0],
    [1,0,0,1],
])

# =========================================
#       Classe da RedeNeural
# =========================================

class RedeNeural:
    def __init__(self, n_inputs, n_hidden, n_outputs, taxa_aprendizado=0.5):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs
        self.lr = taxa_aprendizado

        # Inicializa pesos e bias
        self.w1 = numpy.random.uniform(-1, 1, (n_inputs, n_hidden))
        self.b1 = numpy.zeros((1, n_hidden))
        self.w2 = numpy.random.uniform(-1, 1, (n_hidden, n_outputs))
        self.b2 = numpy.zeros((1, n_outputs))

    def feedforward(self, X):
        self.z1 = numpy.dot(X, self.w1) + self.b1
        self.a1 = sigmoide(self.z1)
        self.z2 = numpy.dot(self.a1, self.w2) + self.b2
        self.a2 = sigmoide(self.z2)
        return self.a2

    def backpropagation(self, X, y):
        saida = self.feedforward(X)
        erro_saida = y - saida
        delta_saida = erro_saida * derivada_sigmoide(saida)
        erro_oculta = delta_saida.dot(self.w2.T)
        delta_oculta = erro_oculta * derivada_sigmoide(self.a1)

        # Atualização dos pesos
        self.w2 += self.a1.T.dot(delta_saida) * self.lr
        self.b2 += numpy.sum(delta_saida, axis=0, keepdims=True) * self.lr
        self.w1 += X.T.dot(delta_oculta) * self.lr
        self.b1 += numpy.sum(delta_oculta, axis=0, keepdims=True) * self.lr

        return erro(y, saida)

    def treinar(self, X, y, epocas=10000, verbose=True):
        for epoca in range(epocas):
            erro = self.backpropagation(X, y)
            if verbose and epoca % 1000 == 0:
                print(f"Época {epoca}, Erro: {erro:.5f}")

    def prever(self, X):
        saida = self.feedforward(X)
        return numpy.round(saida)


# ===============================
#           Teste XOR
# ===============================

def teste_xor():
    print("\n=== Treinando para XOR ===")
    X = numpy.array([[0,0],[0,1],[1,0],[1,1]])
    y = numpy.array([[0],[1],[1],[0]])

    rede = RedeNeural(2, 2, 1, taxa_aprendizado=0.5)
    rede.treinar(X, y, epocas=10000)

    print("\nResultados XOR:")
    for i in range(len(X)):
        print(f"{X[i]} -> {rede.feedforward(X[i])}")

# ===============================
#  Teste display de 7 segmentos
# ===============================

def teste_display():
    print("\n=== Treinando para Display de 7 Segmentos ===")
    rede = RedeNeural(7, 5, 4, taxa_aprendizado=0.3)
    rede.treinar(entrada, saidas, epocas=10000, verbose=False)
    print("\nResultados Display 7 Segmentos (sem ruído):")
    for i in range(len(entrada)):
        pred = numpy.round(rede.feedforward(entrada[i]))
        print(f"{i}: {entrada[i]} -> Previsto: {pred} | Esperado: {saidas[i]}")
    return rede, entrada, saidas

# ===============================
#          Teste com Ruído 
# ===============================

def teste_ruido(rede, entrada, saidas, qtd_testes=5):
    print("\n=== Testando com RUÍDO nos segmentos ===")
    rng = numpy.random.default_rng(42)
    acertos = 0

    for _ in range(qtd_testes):
        idx = rng.integers(0, 10)
        original = entrada[idx].copy()

        # 20% de chance de inverter cada bit (simula falha de LED)
        ruido = rng.choice([0, 1], size=7, p=[0.8, 0.2])
        ruidosa = numpy.abs(original - ruido)

        pred = numpy.round(rede.feedforward(ruidosa))
        ok = numpy.array_equal(pred, saidas[idx])
        acertos += ok

        print(f"Dígito {idx}: Original {original} | Ruidosa {ruidosa} -> {pred} "
              f"| {'Correto' if ok else 'Errado'}")

    print(f"\nTaxa de acerto com ruído: {acertos}/{qtd_testes} ({acertos/qtd_testes*100:.1f}%)")


if __name__ == "__main__":
    teste_xor()
    rede, entrada, saidas = teste_display()
    teste_ruido(rede, entrada, saidas)