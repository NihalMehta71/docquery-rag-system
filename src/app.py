"""
Example command-line entrypoint for DocQuery.
"""

from pathlib import Path
from src.docquery import DocQuery


def main():
    index_path = Path('indices/docquery.faiss')
    metadata_path = Path('indices/metadata.pkl')
    engine = DocQuery(
        index_path=str(index_path),
        metadata_path=str(metadata_path),
        provider='openai',
        model_name='gpt-4.1-mini'
    )

    print('DocQuery is ready. Enter your question below:')
    while True:
        question = input('> ')
        if question.strip().lower() in ['exit', 'quit']:
            break
        response = engine.query(question)
        print('\nAnswer:')
        print(response['answer'])
        print('\nTop sources:')
        for item in response['retrieved_chunks']:
            print(f"- {item['source']} (score: {item['score']:.3f})")
        print('\n---\n')


if __name__ == '__main__':
    main()
