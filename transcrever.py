import whisper
import sys

def transcrever_audio(arquivo):
    print("Carregando modelo avançado... isso pode levar alguns segundos.")
    model = whisper.load_model("large")  # modelo mais avançado e preciso
    resultado = model.transcribe(arquivo, verbose=True)
    print("\nTexto transcrito:\n", resultado["text"])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python transcrever.py arquivo_de_audio")
    else:
        transcrever_audio(sys.argv[1])
