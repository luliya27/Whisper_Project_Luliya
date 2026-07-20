# Whisper Project 研究環境建立

## 目標
在開始實作 Whisper 功能之前，先建立完整的研究與開發環境，確保 Python、虛擬環境、FFmpeg、Whisper 與 PyTorch 都可正常運行。

## 需要建置的項目

1. 安裝 Python
   - 建議版本：Python 3.11
   - 原因：相容性最好、Whisper 支援完整、PyTorch 最穩定
   - 確認指令：`python --version`

2. 建立虛擬環境
   - 建議目錄名稱：`venv`
   - 建立方式：`python -m venv venv`
   - 啟動方式（Windows）：`venv\Scripts\activate`
   - 之後所有套件都安裝在這個虛擬環境中。

3. 安裝 FFmpeg
   - Whisper 轉錄通常需要 FFmpeg 進行音訊處理
   - 確認指令：`ffmpeg -version`

4. 安裝 Whisper
   - 目前有兩種選擇：
     - 官方版本：`pip install openai-whisper`
       - 優點：官方、文件多
       - 缺點：CPU 速度較慢
     - 建議版本：`pip install faster-whisper`
       - 優點：速度快、記憶體小、GPU 支援佳
       - 許多產品目前採用 `faster-whisper`

5. 安裝 PyTorch
   - 依照使用的 GPU 或 CPU 決定安裝方式
   - 例如 NVIDIA GPU：`pip install torch torchvision torchaudio`
   - 如果沒有 GPU，也可先使用 CPU 版本進行研究

## 建議流程
1. 安裝 Python
2. 建立並啟動虛擬環境
3. 安裝 FFmpeg
4. 安裝 Whisper（建議使用 `faster-whisper`）
5. 安裝 PyTorch
6. 測試基本環境是否正常

## 音檔轉錄辨識
- 接著就可以進入「真的拿音檔做轉錄辨識」的練習
   - 把錄音檔放到專案資料夾：建議放在 data 資料夾裡
   - 在專案根目錄執行指令：.\venv\Scripts\python.exe .\scripts\transcribe_audio.py .\data\test語音.wav --output .\outputs\sample.txt
   - 指令-指定語言：.\venv\Scripts\python.exe .\scripts\transcribe_audio.py .\data\test語音.wav --output .\outputs\sample.txt --language zh
   - 指令-指定GPU：.\venv\Scripts\python.exe .\scripts\transcribe_audio.py .\data\test語音.wav --output .\outputs\sample.txt --device cuda --compute-type float16
   <!-- 指定繁體中文 -->
   - 改寫在腳本中，安裝套件OpenCC

   <!-- 批次轉錄多個音檔 -->
   <!-- 轉錄結果會儲存成對應的文字檔到 outputs -->
   - .\venv\Scripts\python.exe .\scripts\transcribe_audio_multiple.py .\data --output-dir .\outputs
   - .\venv\Scripts\python.exe .\scripts\transcribe_audio_multiple.py .\data --output-dir .\outputs --language zh

## 備註
- 若未來要使用 GPU，請依據硬體安裝對應版本的 CUDA / cuDNN
- 若使用 CPU，請確認 `torch` 與 `faster-whisper` 可在目前環境下執行
- 以1小時音訊為例：僅使用 CPU 運行： 約 30 至 60 分鐘不等（取決於 CPU 核心數與處理器等級）
