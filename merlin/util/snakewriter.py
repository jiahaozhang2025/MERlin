import importlib
import networkx
from merlin.core import analysistask
from merlin.core import dataset


_TASK_DEFAULT = object()


class SnakemakeRule(object):

    def __init__(self, analysisTask: analysistask.AnalysisTask,
                 pythonPath=None, fragment_batch_size=_TASK_DEFAULT):
        self._analysisTask = analysisTask
        self._pythonPath = pythonPath
        if fragment_batch_size is _TASK_DEFAULT:
            fragment_batch_size = getattr(type(analysisTask),
                                          'default_fragment_batch_size', 1)
        if type(fragment_batch_size) is not int or fragment_batch_size < 1:
            raise ValueError('fragment_batch_size must be a positive integer')
        if fragment_batch_size > 1 and not isinstance(
                analysisTask, analysistask.ParallelAnalysisTask):
            raise ValueError('fragment_batch_size requires a parallel task')
        self._batch_size = fragment_batch_size

    @staticmethod
    def _add_quotes(stringIn):
        return '\'%s\'' % stringIn

    @staticmethod
    def _clean_string(stringIn):
        return stringIn.replace('\\', '/')

    def _fragment_outputs(self, indices):
        pattern = self._analysisTask.dataSet.analysis_done_filename(
            self._analysisTask, '{g}')
        return self._clean_string(
            f'expand({self._add_quotes(pattern)}, g={indices!r})')

    def _generate_output(self) -> str:
        if isinstance(self._analysisTask, analysistask.ParallelAnalysisTask):
            return self._clean_string(
                self._add_quotes(
                    self._analysisTask.dataSet.analysis_done_filename(
                        self._analysisTask, '{i}')))
        else:
            return self._clean_string(
                self._add_quotes(
                    self._analysisTask.dataSet.analysis_done_filename(
                        self._analysisTask)))

    def _generate_current_task_inputs(self):
        # A task with no standalone outputs still supplies parameters to its
        # consumers. Keep its prerequisites (e.g. warp and hot pixels) in the DAG.
        def markers(task):
            for name in task.get_dependencies():
                dep = task.dataSet.load_analysis_task(name)
                if (isinstance(dep, analysistask.ParallelAnalysisTask)
                        and not dep.required_fragments()):
                    yield from markers(dep)
                else:
                    yield self._add_quotes(dep.dataSet.analysis_done_filename(dep))

        return self._clean_string(','.join(dict.fromkeys(markers(self._analysisTask))))

    def _generate_message(self, indices='{wildcards.i}') -> str:
        messageString = \
            ''.join(['Running ', self._analysisTask.get_analysis_name()])
        if isinstance(self._analysisTask, analysistask.ParallelAnalysisTask):
            messageString += ' ' + indices
        return self._add_quotes(messageString)

    def _base_shell_command(self) -> str:
        if self._pythonPath is None:
            shellString = 'python '
        else:
            shellString = self._clean_string(self._pythonPath) + ' '
        shellString += ''.join(
            ['-m merlin -t ',
             self._clean_string(self._analysisTask.analysisName),
             ' -e \"',
             self._clean_string(self._analysisTask.dataSet.dataHome), '\"',
             ' -s \"',
             self._clean_string(self._analysisTask.dataSet.analysisHome),
             '\"'])
        return shellString

    def _generate_shell(self, indices='{wildcards.i}') -> str:
        shellString = self._base_shell_command()
        if isinstance(self._analysisTask, analysistask.ParallelAnalysisTask):
            shellString += ' -i ' + indices
        shellString += ' ' + self._clean_string(
            self._analysisTask.dataSet.dataSetName)
        return self._add_quotes(shellString)

    def _generate_done_shell(self) -> str:
        """ Check done shell command for parallel analysis tasks
        """
        shellString = self._base_shell_command()
        shellString += ' --check-done'
        shellString += ' ' + self._clean_string(
            self._analysisTask.dataSet.dataSetName)
        return self._add_quotes(shellString)

    def _jobs(self):
        """Yield the rule name, fragment markers and CLI selection per job."""
        task = self._analysisTask
        name = task.get_analysis_name()
        if not isinstance(task, analysistask.ParallelAnalysisTask):
            yield name, self._generate_output(), ''
            return
        indices = task.required_fragments()
        if not indices:
            return
        if self._batch_size == 1:
            yield name, self._generate_output(), '{wildcards.i}'
            return
        for start in range(0, len(indices), self._batch_size):
            group = indices[start:start + self._batch_size]
            first, last = group[0], group[-1]
            if len(group) > 1 and last - first + 1 == len(group):
                selection = f'{first}-{last}'
            else:
                selection = ','.join(map(str, group))
            yield (f'{name}_batch_{first}', self._fragment_outputs(group),
                   selection)

    def as_string(self) -> str:
        task = self._analysisTask
        inputs = self._generate_current_task_inputs()
        fullString = ''.join(
            f'rule {name}:\n\tinput: {inputs}\n\toutput: {outputs}\n'
            f'\tmessage: {self._generate_message(indices)}\n'
            f'\tshell: {self._generate_shell(indices)}\n\n'
            for name, outputs, indices in self._jobs())
        if fullString and isinstance(task, analysistask.ParallelAnalysisTask):
            name = task.get_analysis_name()
            done = self._clean_string(task.dataSet.analysis_done_filename(task))
            fullString += (
                f'rule {name}Done:\n\tinput: {self.full_output()}\n'
                f'\toutput: {self._add_quotes(done)}\n'
                f"\tmessage: 'Checking {name} done'\n"
                f'\tshell: {self._generate_done_shell()}\n\n')
        return fullString

    def full_output(self) -> str:
        if isinstance(self._analysisTask, analysistask.ParallelAnalysisTask):
            indices = self._analysisTask.required_fragments()
            if not indices:
                return self._generate_current_task_inputs()
            return self._fragment_outputs(indices)
        return self._generate_output()


class SnakefileGenerator(object):

    def __init__(self, analysisParameters, dataSet: dataset.DataSet,
                 pythonPath: str = None):
        self._analysisParameters = analysisParameters
        self._dataSet = dataSet
        self._pythonPath = pythonPath

    def _parse_parameters(self):
        analysisTasks = {}
        rules = {}
        for tDict in self._analysisParameters['analysis_tasks']:
            analysisModule = importlib.import_module(tDict['module'])
            analysisClass = getattr(analysisModule, tDict['task'])
            analysisParameters = tDict.get('parameters')
            analysisName = tDict.get('analysis_name')
            newTask = analysisClass(
                    self._dataSet, analysisParameters, analysisName)
            name = newTask.get_analysis_name()
            if name in analysisTasks:
                raise Exception('Analysis tasks must have unique names. ' +
                                name + ' is redundant.')
            # Keep scheduling policy out of saved analysis parameters.
            rules[name] = SnakemakeRule(
                newTask, self._pythonPath, tDict.get('fragment_batch_size', _TASK_DEFAULT))
            # TODO This should be more careful to not overwrite an existing
            # analysis task that has already been run.
            newTask.save()
            analysisTasks[name] = newTask
        return analysisTasks, rules

    def _identify_terminal_tasks(self, analysisTasks):
        taskGraph = networkx.DiGraph()
        for x in analysisTasks.keys():
            taskGraph.add_node(x)

        for x, a in analysisTasks.items():
            for d in a.get_dependencies():
                taskGraph.add_edge(d, x)

        return [k for k, v in taskGraph.out_degree if v == 0]

    def generate_workflow(self) -> str:
        """Generate a snakemake workflow for the analysis parameters
        of this SnakemakeGenerator and save the workflow into the dataset.

        Returns:
            the path to the generated snakemake workflow
        """
        analysisTasks, ruleList = self._parse_parameters()
        terminalTasks = self._identify_terminal_tasks(analysisTasks)

        targets = (ruleList[x].full_output() for x in terminalTasks)
        workflowString = ('rule all: \n\tinput: ' +
                          ','.join(filter(None, targets)) + '\n\n')
        workflowString += '\n'.join([x.as_string() for x in ruleList.values()])

        return self._dataSet.save_workflow(workflowString)
