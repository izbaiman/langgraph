# target_repo

A deliberately tiny repository for the agent to practice on.

To restore it after an agent run:

    git checkout -- workspace/target_repo

## How to Use the Advanced Calculator

1. Import the calculator module:
    ```python
    from calculator import add, subtract, multiply, divide, remainder, exponentiation, square_root, logarithm
    ```
2. Use the functions as needed:
    ```python
    result = add(2, 3)
    print(result)  # Output: 5
    ```

## Running Tests

To run the tests, use the following command:

    pytest test_calculator.py
