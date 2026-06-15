# WorkoutBot — Streamlit + LangGraph + Groq

## Варіант
Варіант 5: фітнес-тренер WorkoutBot.

## Опис
WorkoutBot — веб-застосунок для планування тренувань, створення тижневого плану, відстеження виконання та отримання рекомендацій від AI-агента.

## Реалізовано
- Streamlit UI
- чат через `st.chat_message()` та `st.chat_input()`
- збереження історії через `st.session_state`
- інтеграція Groq LLM через LangChain
- LangGraph ReAct agent
- інструменти агента:
  - `add_workout_day(day, exercises)`
  - `get_workout_for_day(day)`
  - `weekly_summary()`
  - `calculator(expression)`
- sidebar з налаштуваннями
- `st.radio()` для рівня та групи м'язів
- `st.slider()` для тривалості тренування
- `st.data_editor()` для редагування плану
- `st.success()`, `st.warning()`, `st.info()` для повідомлень
- `st.tabs()`
- `st.metric()`
- `st.progress()`
- експорт історії чату через `st.download_button()`
- CSS-стилізація

## Запуск у Colab
1. Встановити залежності.
2. Додати Groq API key.
3. Запустити Streamlit через localtunnel.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Тестові запити
1. Склади тренування на понеділок для грудей та трицепса.
2. Що в мене на сьогодні?
3. Додай кардіо на середу, 30 хвилин.
4. Покажи мій тижневий план.
5. Порахуй навантаження: 4*12*30.
6. Склади легке full body тренування на 45 хвилин.
