# Sistema de Reconhecimento Facial

Aplicação acadêmica de detecção e comparação facial. A interface web roda o reconhecimento no navegador; o projeto também mantém o servidor Flask e a ferramenta OpenCV de linha de comando.

## Publicar no GitHub Pages

A versão do Pages é estática e não precisa de Flask nem de um Codespace.

1. Envie `index.html`, `static/` e os demais arquivos do projeto para a branch `main`.
2. No GitHub, abra **Settings → Pages**.
3. Em **Build and deployment**, selecione **Deploy from a branch**, escolha `main` e a pasta `/(root)`, depois clique em **Save**.
4. Aguarde a publicação e abra <https://eriksantz.github.io/reconhecimento-facial/>.
5. Permita o acesso à câmera. O site usa HTTPS, necessário para a câmera em celulares.

No primeiro acesso, o navegador precisa de internet para carregar a biblioteca e os modelos faciais hospedados no jsDelivr. Detecção e comparação acontecem no próprio navegador; imagens não são enviadas ao Flask. Os descritores de rosto ficam no `localStorage` do navegador atual. Eles não são compartilhados entre dispositivos e são apagados ao limpar os dados do site.

## Executar com Flask

O Flask serve a mesma interface na máquina local e também mantém uma API OpenCV para processamento no servidor.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Abra <http://127.0.0.1:5000>. Pare o servidor com **Ctrl+C**. Para testar no Codespaces, execute:

```bash
HOST=0.0.0.0 PORT=5000 .venv/bin/python app.py
```

Na aba **Ports**, encaminhe a porta `5000`, mantenha a visibilidade **Private** e abra o endereço HTTPS encaminhado. Não exponha o servidor de desenvolvimento nem a API sem proteção: cadastros feitos diretamente pela API OpenCV são salvos em `data/referencias/` na máquina do servidor.

## Aplicação de linha de comando

Inicie a webcam e cadastre rostos pressionando **S**:

```bash
python src/main.py
```

Processe `data/rosto.jpg` e salve a imagem marcada em `data/resultado.jpg`:

```bash
python src/main.py --image
```

Use `--camera 1` para selecionar outro dispositivo; pressione **Q** para sair da janela da webcam.

## Privacidade e limitações

Use somente imagens de participantes que deram consentimento. Dados faciais são biométricos: proteja os cadastros locais e não os publique. Uma correspondência é uma estimativa, não uma confirmação de identidade. O navegador e a ferramenta OpenCV usam modelos e medidas diferentes; seus cadastros não são compartilhados entre si.

## Estrutura

```text
index.html             # entrada estática do GitHub Pages e do Flask
app.py                 # servidor Flask e API OpenCV
static/app.css         # interface responsiva
static/app.js          # detecção, comparação e cadastros no navegador
src/main.py            # webcam, imagens e reconhecimento OpenCV/CLI
data/                  # imagens e referências locais; não publicar
requirements.txt       # dependências Python
```
