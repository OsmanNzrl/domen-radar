# Domen Radar

Təhlükəli (fişinq/zərərli) domenləri aşkarlayan sistemin veb interfeysi.
Arxa planda əvvəlki ilə eyni sistem işləyir: ML ansamblı + ekspert qaydaları + Gemini AI.

## İşə salmaq
1. Zip-i qovluğa çıxarın (Extract All).
2. `BASLAT.bat` faylını açın. İlk dəfə kitabxanalar qurulur, sonra brauzer avtomatik açılır (http://127.0.0.1:8765/).
3. Domen və ya URL yazıb **Yoxla** düyməsini basın.
Bağlamaq üçün CMD pəncərəsini bağlayın.

## Gemini AI
`gemini_key.txt` faylına API açarını yazın (bir sətir). Açar yoxdursa, sistem yalnız ML və qaydalarla işləyir.
Model: `gemini-3.5-flash-lite`. Google-a yalnız host adı göndərilir.
**Zip-i başqasına verməzdən əvvəl `gemini_key.txt` faylını silin.**

## Fayllar
- `server.py` yerli veb server (yalnız 127.0.0.1), `web/index.html` interfeys
- `engine.py` təhlil mühərriki, `explain.py` qaydalar, `ai_review.py` Gemini, `features.py` əlamətlər
- `domain_model.joblib` öyrədilmiş model, `train.py` təlim kodu
- `qiymetlendirme/metrics.json` test nəticələri
