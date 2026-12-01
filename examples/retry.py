"""Retry a deliberately transient failure without a network dependency."""
from smartlangchain import RunnableLambda, RunnableWithRetry

attempts = 0


def fetch(value):
    global attempts
    attempts += 1
    if attempts == 1:
        raise TimeoutError("simulated temporary timeout")
    return "结果：" + value


if __name__ == "__main__":
    operation = RunnableWithRetry(RunnableLambda(fetch), retry_exceptions=(TimeoutError,), max_attempts=2)
    print(operation.invoke("示例"))
    print("尝试次数：", attempts)
