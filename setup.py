from setuptools import setup, find_packages

with open('README.md', 'r', encoding='utf-8') as fh:
    long_description = fh.read()

with open('requirements.txt', 'r', encoding='utf-8') as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith('#')]

setup(
    name='docquery-rag-system',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='Production RAG system for semantic search and LLM-powered Q&A.',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/docquery-rag-system',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.9',
    install_requires=requirements,
    extras_require={
        'dev': ['pytest', 'black', 'flake8'],
    },
)
