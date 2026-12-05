from sys import exit
from .api import QwRTO
from .helper import CLI
from .retrieval import src_label

if __name__ == "__main__":
    clargs = CLI().parse()
    api = QwRTO(directory=clargs.dir,identity=clargs.username,collection_name=clargs.collection_name,vector_dim=clargs.dim,chatbot_config=clargs.chatbot_conf,prompt_optim_config=clargs.prompt_optim_conf)
    if clargs.dir: api.index_directory(recreate=clargs.new_sess)
    if clargs.query:
        result = api.retrieve(clargs.query)
        if not result.hits:
            print("No context found for query")
            exit(0)
        print(f"\nAnswer:\n{api.answer_result(result)}")
        print("\nSourced from:")
        for point in result.hits:
            payload = point.payload or {}
            page = f", page {payload['page']}" if payload.get("page") is not None else ""
            print(f"- {src_label(payload)}{page} (level {payload.get('level', '?')})")
