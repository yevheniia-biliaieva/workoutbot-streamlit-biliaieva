import os
import ast
import operator as op
from typing import List, Dict

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent


WORKOUT_PLAN: List[Dict[str, str]] = []


def get_plan_records():
    return WORKOUT_PLAN


def update_plan_records(records):
    global WORKOUT_PLAN
    WORKOUT_PLAN = records


@tool
def add_workout_day(day: str, exercises: str) -> str:
    """
    Додає або оновлює тренування на конкретний день.
    day: день тижня
    exercises: опис вправ
    """
    global WORKOUT_PLAN

    for item in WORKOUT_PLAN:
        if item["day"].lower() == day.lower():
            item["exercises"] = exercises
            return f"План на {day} оновлено: {exercises}"

    WORKOUT_PLAN.append({
        "day": day,
        "exercises": exercises,
        "status": "заплановано"
    })

    return f"Тренування на {day} додано: {exercises}"


@tool
def get_workout_for_day(day: str) -> str:
    """
    Повертає тренування на конкретний день.
    """
    for item in WORKOUT_PLAN:
        if item["day"].lower() == day.lower():
            return f"{item['day']}: {item['exercises']} | статус: {item['status']}"

    return f"На {day} тренування ще не заплановано."


@tool
def weekly_summary() -> str:
    """
    Повертає тижневий план тренувань.
    """
    if not WORKOUT_PLAN:
        return "Тижневий план ще порожній."

    result = "Тижневий план:\n"
    for item in WORKOUT_PLAN:
        result += f"- {item['day']}: {item['exercises']} | {item['status']}\n"

    return result


_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Недозволений вираз")


@tool
def calculator(expression: str) -> str:
    """
    Безпечний калькулятор для розрахунку навантаження.
    Наприклад: 4*12*30
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return f"Результат: {result}"
    except Exception:
        return "Не вдалося обчислити вираз. Використай простий формат, наприклад: 4*12*30."


def build_agent(api_key: str, temperature: float = 0.3):
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=temperature,
    )

    tools = [
        add_workout_day,
        get_workout_for_day,
        weekly_summary,
        calculator,
    ]

    system_prompt = """
Ти WorkoutBot — AI-фітнес-тренер у Streamlit-застосунку.

Твої задачі:
- складати тренування по днях;
- враховувати рівень користувача;
- давати короткі, практичні рекомендації;
- використовувати інструменти, коли треба додати план, отримати день, показати тиждень або порахувати навантаження.

Відповідай українською.
Не давай медичних діагнозів.
Якщо вправа може бути травмонебезпечною — попередь про техніку.
"""

    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )


def call_agent(agent, user_message: str, thread_id: str = "default-thread") -> str:
    config = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke(
        {"messages": [("user", user_message)]},
        config=config,
    )

    messages = result.get("messages", [])
    if not messages:
        return "Не вдалося отримати відповідь агента."

    return messages[-1].content
