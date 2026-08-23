# 🏋️‍♂️ Análise de Agachamento com Visão Computacional

Sistema inteligente de análise de exercícios físicos utilizando **Visão Computacional** e **Machine Learning** com **MediaPipe Pose** e **OpenCV**. O programa monitora a postura do atleta pela webcam em tempo real, valida a profundidade dos agachamentos, conta repetições e mantém um histórico e ranking de desempenho.

---

### ✨ Funcionalidades

* 🎯 **Detecção de Postura em Tempo Real:** Mapeamento dos pontos corporais (ombros, quadris, joelhos e tornozelos) com MediaPipe Pose.
* 📏 **Cálculo de Ângulo:** Cálculo geométrico do ângulo de flexão do joelho.
* 📊 **Validação de Profundidade:** Identificação da profundidade do agachamento com feedback visual ao vivo.
* 📋 **Histórico de Desempenho:** Salvamento automático das sessões no arquivo `historico.csv`.
* 🏆 **Ranking de Atletas:** Ranking ao vivo comparando a contagem de repetições e profundidade dos atletas registrados.

---

### 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python 3
* **Visão Computacional:** OpenCV (`opencv-python`)
* **Detecção Corporal:** MediaPipe Pose Landmarker
* **Processamento Numérico:** NumPy

---

### 🚀 Como Executar o Projeto

1. Clone o repositório:
   ```bash
   git clone https://github.com/SeuUsuario/NomeDoRepositorio.git
   cd NomeDoRepositorio
   ```

2. Crie e ative um ambiente virtual (`venv`):
   ```bash
   python -m venv venv
   # No Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # No Linux/macOS:
   source venv/bin/activate
   ```

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Execute a aplicação:
   ```bash
   python agachamento.py
   ```

---

### 🎮 Comandos do Teclado

| Tecla | Ação |
| :--- | :--- |
| **`T`** | Exibe / oculta o ranking de atletas na tela |
| **`R`** | Zera a contagem de repetições da sessão atual |
| **`ESC` / `Q`** | Salva a sessão e encerra a aplicação |
