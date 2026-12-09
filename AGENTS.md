# Project Overview

- This is an AI-01 Python AI Engineering project.
- Use Python 3.12.
- Build modular, readable, and maintainable Python code.
- Use Pydantic for data validation.
- Use pydantic-settings for application configuration.
- Use type hints for functions and variables where appropriate.

# Development Environment

- Use `uv` for dependency management.
- Install project dependencies with `uv sync`.
- Run Python and project commands in the `uv` environment.
- Do not use requirements.txt or other dependency managers unless the project is deliberately migrated.
- Keep dependencies declared in `pyproject.toml`.

# Project Structure

- Follow the src layout.
- Place application package code in `src/ai_lab/`.
- Keep reusable logic separate from entry points and scripts.
- Add tests in the `tests/` directory.
- Keep one clear responsibility per module and function.
- Do not place unrelated features in a module.

# Coding Standards

- Write beginner-friendly, clear, and explicit code.
- Use descriptive names for variables, functions, classes, and modules.
- Add type hints to function parameters and return values.
- Add type hints to important variables when they improve clarity.
- Prefer standard library and existing project dependencies.
- Use Pydantic models to validate structured data.
- Use pydantic-settings for environment-based configuration.
- Keep functions small and focused.
- Handle errors explicitly and avoid broad exception handling.
- Use Ruff for consistent linting and formatting.
- Format code with double quotes and four-space indentation.

# Configuration and Secret Management

- Use environment variables for configuration.
- Never hardcode API keys, passwords, tokens, or other secrets.
- Do not commit `.env` files or secret values.
- Use pydantic-settings to load and validate environment variables.
- Provide safe defaults only for non-sensitive configuration.
- Validate required settings at startup.
- Keep secret and configuration examples free of real credentials.

# Async HTTP Guidelines

- Use `httpx` for HTTP requests.
- Use `asyncio` and `async/await` for asynchronous operations.
- Use `httpx.AsyncClient` for reusable asynchronous HTTP connections.
- Set a timeout for every HTTP request or configure an explicit client timeout.
- Implement retries for temporary request failures, such as timeouts and transient HTTP errors.
- Limit retry attempts and use bounded delays.
- Call `raise_for_status()` when HTTP status errors should fail a request.
- Catch only the HTTP exceptions needed to return or handle a useful error.
- Avoid blocking network calls inside async functions.

# Testing Guidelines

- Write automated tests with pytest.
- Maintain at least 8 meaningful tests.
- Test both normal behavior and relevant edge cases.
- Mock HTTP responses and HTTP clients in tests.
- Never make real external API calls during tests.
- Use fixtures for reusable setup and test configuration.
- Keep tests isolated, reproducible, and independent.
- Use clear test names that describe the behavior being checked.
- Calculate expected values from test setup rather than relying on fixed external results.
- Run tests from the project root with `uv run pytest`.

# Code Quality Checks

- Run Ruff linting before committing changes:

  `uv run ruff check .`

- Run Ruff formatting before committing changes:

  `uv run ruff format .`

- Run the test suite before committing changes:

  `uv run pytest`

- Fix lint, formatting, or test failures before committing.
- Do not ignore or suppress failures without a clear, documented reason.

# Git and Commit Guidelines

- Review changes before committing.
- Keep commits focused on one complete change.
- Write short, descriptive commit messages.
- Do not commit generated files, caches, virtual environments, or secrets.
- Do not commit incomplete or failing code.
- Use the repository's existing branch and workflow conventions.
