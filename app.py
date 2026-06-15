import os
import json
import time
import uuid
import pandas as pd
import streamlit as st

from langchain_groq import ChatGroq
from agent import build_agent, call_agent, get_plan_records, update_plan_records


st.set_page_config(
    page_title="WorkoutBot",
    page_icon="💪",
    layout="wide"
)


st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 0;
}
.subtitle {
    font-size: 18px;
    color: #777;
    margin-bottom: 25px;
}
.card {
    padding: 16px;
    border-radius: 16px;
    background: #f7f7f9;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Привіт! Я WorkoutBot. Можу скласти тренування, додати день у план або показати тижневий розклад."
            }
        ]

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    if "workouts_completed" not in st.session_state:
        st.session_state.workouts_completed = 0

    if "streak" not in st.session_state:
        st.session_state.streak = 0


@st.cache_resource
def get_llm(api_key: str, temperature: float):
    return ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=temperature,
    )


@st.cache_resource
def get_agent(api_key: str, temperature: float):
    return build_agent(api_key, temperature)


def stream_text(text: str):
    for word in text.split():
        yield word + " "
        time.sleep(0.03)


def normal_chat_response(llm, messages, system_prompt):
    lc_messages = [("system", system_prompt)]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            lc_messages.append(("user", content))
        elif role == "assistant":
            lc_messages.append(("assistant", content))

    for chunk in llm.stream(lc_messages):
        if chunk.content:
            yield chunk.content


init_state()
api_key = get_api_key()


with st.sidebar:
    st.header("💪 Мої налаштування")

    mode = st.radio(
        "Режим роботи",
        ["Звичайний чат", "Агент з інструментами"]
    )

    fitness_level = st.radio(
        "Рівень підготовки",
        ["🌱 Початківець", "💪 Середній", "🔥 Просунутий"]
    )

    muscle_group = st.radio(
        "Тип тренування / група м'язів",
        ["Груди", "Спина", "Ноги", "Плечі", "Руки", "Кардіо", "Full body"]
    )

    workout_duration = st.slider(
        "Тривалість тренування, хв",
        min_value=15,
        max_value=90,
        value=45,
        step=15
    )

    temperature = st.slider(
        "Температура моделі",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1
    )

    st.session_state.fitness_settings = {
        "level": fitness_level,
        "duration": workout_duration,
        "muscle_group": muscle_group
    }

    st.divider()
    st.header("📊 Статистика")

    col1, col2 = st.columns(2)
    col1.metric("Тренувань", st.session_state.workouts_completed)
    col2.metric("🔥 Streak", f"{st.session_state.streak} дн.")

    progress = min(st.session_state.workouts_completed / 5, 1.0)
    st.progress(progress)

    if st.button("✅ Позначити тренування виконаним"):
        st.session_state.workouts_completed += 1
        st.session_state.streak += 1
        st.success("Тренування зараховано!")

    if st.session_state.streak >= 7:
        st.success(f"🎉 {st.session_state.streak} днів поспіль — сильна дисципліна!")
    elif st.session_state.streak >= 3:
        st.info(f"💪 {st.session_state.streak} дні поспіль. Продовжуй у тому ж темпі.")
    else:
        st.warning("Почни з малого: 20–30 хвилин вже достатньо.")

    st.divider()
    st.subheader("📅 План на тиждень")

    workout_plan = get_plan_records()

    if workout_plan:
        df = pd.DataFrame(workout_plan)
    else:
        df = pd.DataFrame(columns=["day", "exercises", "status"])

    edited_df = st.data_editor(
        df,
        use_container_width=True,
        num_rows="dynamic"
    )

    if st.button("💾 Зберегти зміни в плані"):
        update_plan_records(edited_df.to_dict("records"))
        st.success("План оновлено!")

    st.divider()

    if st.button("🧹 Очистити історію чату"):
        st.session_state.messages = []
        st.success("Історію очищено.")

    chat_json = json.dumps(
        st.session_state.messages,
        ensure_ascii=False,
        indent=2
    )

    st.download_button(
        "⬇️ Експорт історії JSON",
        data=chat_json,
        file_name="workoutbot_chat_history.json",
        mime="application/json"
    )

    with st.expander("ℹ️ Про застосунок"):
        st.write("""
        WorkoutBot — це AI-фітнес-тренер на базі Streamlit, Groq та LangGraph.
        Він може створювати тренування, редагувати тижневий план і рахувати навантаження.
        """)


st.markdown('<p class="main-title">💪 WorkoutBot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">AI-фітнес-тренер для планування тренувань і відстеження прогресу</p>',
    unsafe_allow_html=True
)


if not api_key:
    st.error("Немає GROQ_API_KEY. Додай ключ у .streamlit/secrets.toml або змінну середовища.")
    st.stop()


tab_chat, tab_plan, tab_tests = st.tabs(["💬 Чат", "📅 План", "🧪 Тестові сценарії"])


with tab_chat:
    system_prompt = st.text_area(
        "Системний промпт",
        value=f"""
Ти WorkoutBot — фітнес-тренер.
Рівень користувача: {fitness_level}.
Бажана тривалість тренування: {workout_duration} хв.
Фокус тренування: {muscle_group}.

Відповідай українською.
Давай конкретні плани: вправа, підходи, повторення, відпочинок.
Не перевантажуй відповідь.
""",
        height=160
    )

    st.caption(
        f"Режим: {mode} | Рівень: {fitness_level} | Фокус: {muscle_group} | {workout_duration} хв"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_message = st.chat_input("Напиши запит до WorkoutBot...")

    if user_message:
        st.session_state.messages.append({
            "role": "user",
            "content": user_message
        })

        with st.chat_message("user"):
            st.markdown(user_message)

        with st.chat_message("assistant"):
            with st.spinner("WorkoutBot думає..."):
                if mode == "Агент з інструментами":
                    agent = get_agent(api_key, temperature)
                    full_prompt = f"""
Контекст користувача:
- Рівень: {fitness_level}
- Тривалість: {workout_duration} хв
- Фокус: {muscle_group}

Запит:
{user_message}
"""
                    response = call_agent(
                        agent,
                        full_prompt,
                        thread_id=st.session_state.thread_id
                    )
                    final_response = st.write_stream(stream_text(response))
                else:
                    llm = get_llm(api_key, temperature)
                    final_response = st.write_stream(
                        normal_chat_response(
                            llm,
                            st.session_state.messages,
                            system_prompt
                        )
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_response
        })


with tab_plan:
    st.subheader("📅 Поточний тижневий план")

    plan = get_plan_records()

    if plan:
        st.dataframe(pd.DataFrame(plan), use_container_width=True)
    else:
        st.info("План ще порожній. Попроси агента скласти тренування.")

    st.subheader("➕ Швидке додавання тренування")

    with st.form("quick_add_workout"):
        day = st.selectbox(
            "День",
            ["Понеділок", "Вівторок", "Середа", "Четвер", "Пʼятниця", "Субота", "Неділя"]
        )

        exercises = st.text_area(
            "Вправи",
            placeholder="Наприклад: жим лежачи 4x10, віджимання 3x12, французький жим 3x10"
        )

        submitted = st.form_submit_button("Додати в план")

        if submitted:
            records = get_plan_records()
            records.append({
                "day": day,
                "exercises": exercises,
                "status": "заплановано"
            })
            update_plan_records(records)
            st.success(f"Тренування на {day} додано.")


with tab_tests:
    st.subheader("🧪 Приклади для тестування")

    st.markdown("""
    Скопіюй ці запити в чат у режимі **Агент з інструментами**:

    1. Склади тренування на понеділок для грудей та трицепса.
    2. Додай кардіо на середу, 30 хвилин.
    3. Що в мене на середу?
    4. Покажи мій тижневий план.
    5. Порахуй навантаження: 4 підходи по 12 повторень з вагою 30 кг.
    6. Склади легке full body тренування на 45 хвилин для початківця.
    """)

    st.info("Цей блок можна використати для README або демонстрації роботи.")
