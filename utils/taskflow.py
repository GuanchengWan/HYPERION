from tasks.node_classification_task import NodeClassificationTask
from tasks.node_perturbation_classification_task import NodePerturbationClassificationTask
from tasks.visual import VisualTask

class TaskFlow:
    def __init__(self, args):
        self.args = args
        if args.task == "node_classification":
            self.task = NodeClassificationTask(args)
        elif args.task == 'node_perturbation_classification':
            self.task = NodePerturbationClassificationTask(args)
        elif args.task == 'visual':
            self.task = VisualTask(args)

    def run(self):
        self.task.run()

