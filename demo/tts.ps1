Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Huihui Desktop')
$s.Rate = 2
$s.Volume = 100
$text = Get-Content -Raw -Encoding UTF8 'demo/narration.txt'
$s.SetOutputToWaveFile('demo/raw/narration.wav')
$s.Speak($text)
$s.Dispose()
Write-Output 'tts done'
