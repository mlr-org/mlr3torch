#' @title Convert a Graph to a Torch Learner
#'
#' @description
#' Converts a [`Graph`][mlr3pipelines::Graph] representing a deep learning pipeline into a
#' [`GraphLearnerTorch`].
#' The graph either builds the network from `PipeOpTorch` operators and ends in a
#' [`PipeOpTorchModel`][mlr_pipeops_torch_model], or its base learner is a [`LearnerTorch`], e.g.
#' `po("scale") %>>% lrn("classif.mlp")`.
#' If the graph branches between several base learners, all of them have to be of this kind.
#'
#' [`as_learner()`][mlr3::as_learner] also returns a [`GraphLearnerTorch`] for such graphs, see
#' [`as_learner.GraphTorch()`].
#' In contrast to it, `as_learner_torch()` throws an error for other graphs, always clones the graph, and its
#' id defaults to `"<task_type>.graph"`.
#'
#' @param x (any)\cr
#'   The object to convert, e.g. a [`Graph`][mlr3pipelines::Graph].
#' @param id (`character(1)`)\cr
#'   The id of the learner. Defaults to `"<task_type>.graph"`.
#' @param ... (any)\cr
#'   Unused.
#'
#' @return [`GraphLearner`][mlr3pipelines::GraphLearner]
#' @family Graph Network
#' @family Learner
#' @include LearnerTorch.R
#' @export
#' @examplesIf torch::torch_is_installed()
#' graph = po("scale") %>>%
#'   po("torch_ingress_num") %>>%
#'   nn("linear", out_features = 10) %>>%
#'   nn("relu") %>>%
#'   nn("head") %>>%
#'   po("torch_loss", "cross_entropy") %>>%
#'   po("torch_optimizer", "adam", lr = 0.1) %>>%
#'   po("torch_model_classif", epochs = 1, batch_size = 32)
#'
#' learner = as_learner_torch(graph)
#' learner$id
#' learner$param_set$set_values(linear.out_features = 20, torch_optimizer.lr = 0.01)
#'
#' task = tsk("iris")
#' learner$train(task)
#' learner$network
#' learner$predict(task)
#'
#' learner$dataset(task, "train")
as_learner_torch = function(x, ...) {
  UseMethod("as_learner_torch")
}

#' @rdname as_learner_torch
#' @export
as_learner_torch.Graph = function(x, id = NULL, ...) { # nolint
  if ("GraphTorch" %nin% x$graph_class) {
    stopf("Graph is not a torch learner graph, because not all of its base learners are a PipeOpTorchModel or a PipeOpLearner with a LearnerTorch; add e.g. po(\"torch_model_classif\") to its end.") # nolint
  }
  learner = GraphLearnerTorch$new(graph = x, id = id)
  if (is.null(id)) {
    learner$id = paste0(learner$task_type, ".graph")
  }
  learner
}

#' @rdname as_learner_torch
#' @export
as_learner_torch.PipeOp = function(x, ...) { # nolint
  as_learner_torch(as_graph(x), ...)
}

#' @rdname as_learner_torch
#' @export
as_learner_torch.GraphLearner = function(x, id = x$id, ...) { # nolint
  as_learner_torch(x$graph, id = id, ...)
}

#' @title Convert a Graph to a GraphLearnerTorch with as_learner()
#'
#' @description
#' The method of [`as_learner()`][mlr3::as_learner] that converts a [`Graph`][mlr3pipelines::Graph] whose base
#' learners are all [`LearnerTorch`]es into a [`GraphLearnerTorch`].
#' The `$graph_class` field of a [`LearnerTorch`] is `"GraphTorch"`, which makes [`as_learner()`][mlr3::as_learner]
#' call this method for such a graph, although the graph does not inherit from `"GraphTorch"`.
#' See Section *Specialized GraphLearners* of [`as_learner.Graph()`][mlr3pipelines::as_learner.Graph] for details.
#'
#' @param x ([`Graph`][mlr3pipelines::Graph])\cr
#'   The graph to convert.
#' @param clone (`logical(1)`)\cr
#'   Whether to deep clone `x`.
#'   If `FALSE` (default), `x` is wrapped by reference.
#' @param discard_state (`logical(1)`)\cr
#'   Has no effect, since the resulting learner is always untrained.
#' @param ... (any)\cr
#'   Must be empty.
#' @param id (`character(1)` | `NULL`)\cr
#'   The id of the learner.
#'   If `NULL` (default), the ids of the operators in `x` are concatenated.
#' @param param_vals (named `list()`)\cr
#'   Hyperparameter values of the learner.
#' @param task_type (`character(1)` | `NULL`)\cr
#'   The task type of the learner.
#'   If `NULL` (default), it is inferred from `x`.
#' @param predict_type (`character(1)` | `NULL`)\cr
#'   The predict type of the learner.
#'   If `NULL` (default), it is inferred from `x`.
#'
#' @return [`GraphLearnerTorch`]
#' @family Learner
#' @export
#' @examplesIf torch::torch_is_installed()
#' learner = as_learner(po("scale") %>>% lrn("classif.mlp", epochs = 1, batch_size = 32))
#' class(learner)
#' learner$dataset(tsk("iris"))
as_learner.GraphTorch = function(x, clone = FALSE, discard_state = FALSE, ..., id = NULL, param_vals = list(), # nolint
  task_type = NULL, predict_type = NULL) {
  assert_empty_ellipsis(...)
  assert_flag(discard_state)
  GraphLearnerTorch$new(x, id = id, param_vals = param_vals, task_type = task_type, predict_type = predict_type,
    clone_graph = clone)
}

#' @title Graph Learner for Torch Networks
#'
#' @description
#' The [`GraphLearner`][mlr3pipelines::GraphLearner] that [`as_learner()`][mlr3::as_learner] and
#' [`as_learner_torch()`] return for graphs whose base learners are [`LearnerTorch`]es.
#' On top of a `GraphLearner` it has the `$network`, `$loss`, `$optimizer` and `$callbacks` fields
#' and the `$dataset()` method of a [`LearnerTorch`].
#' If the graph contains a [`PipeOpTorchModel`][mlr_pipeops_torch_model], the loss, optimizer and
#' callbacks are those of its configuring operators, otherwise those of its base [`LearnerTorch`].
#' The base learner can also be a [`GraphLearner`][mlr3pipelines::GraphLearner] of such a graph.
#'
#' These fields and methods refer to the base learner that the selection of the
#' [`PipeOpBranch`][mlr3pipelines::PipeOpBranch] operators in the graph activates.
#' They throw an error if there is no unique active base learner, e.g. for an ensemble of several torch
#' learners, or if the selection of a branch is not set, e.g. because it is tuned.
#'
#' It is not in the [`mlr_learners`][mlr3::mlr_learners] dictionary, because it cannot be
#' constructed without a graph.
#'
#' @family Learner
#' @export
GraphLearnerTorch = R6Class("GraphLearnerTorch",
  inherit = GraphLearner,
  public = list(
    #' @description
    #' Create the dataset for a task, i.e. the tensors that are fed to the network.
    #' @param task [`Task`][mlr3::Task]\cr
    #'   The task.
    #' @param stage (`character(1)`)\cr
    #'   Whether to create the dataset the way `$train()` does (`"train"`) or the way `$predict()`
    #'   does (`"predict"`).
    #'   Defaults to `"predict"` for a trained learner and to `"train"` otherwise, because the
    #'   prediction phase reuses the state that the operators before the ingress fitted during
    #'   training.
    #' @return [`dataset`][torch::dataset]
    dataset = function(task, stage = if (is.null(self$model)) "train" else "predict") {
      assert_task(task)
      assert_choice(stage, c("train", "predict"))
      if (stage == "predict" && is.null(self$model)) {
        stopf("Learner '%s' must be trained before the data of the prediction phase can be created, because the operators before its ingress have not been fitted yet.", self$id) # nolint
      }
      graph_learner_torch_dataset(self, task, stage)
    }
  ),
  active = list(
    #' @field network ([`nn_module`][torch::nn_module])\cr
    #' The network of the trained learner, i.e. `$base_learner()$network`.
    network = function(rhs) {
      assert_ro_binding(rhs)
      self$base_learner()$network
    },
    #' @field loss ([`TorchLoss`])\cr
    #' The torch loss, i.e. the one of the graph's [`PipeOpTorchLoss`][mlr_pipeops_torch_loss]
    #' or of its base [`LearnerTorch`].
    #' Read-only, the graph configures it.
    loss = function(rhs) {
      assert_ro_binding(rhs)
      graph_learner_torch_configuration(self, "PipeOpTorchLoss", ".loss", "loss")
    },
    #' @field optimizer ([`TorchOptimizer`])\cr
    #' The torch optimizer, i.e. the one of the graph's
    #' [`PipeOpTorchOptimizer`][mlr_pipeops_torch_optimizer] or of its base [`LearnerTorch`].
    #' Read-only, the graph configures it.
    optimizer = function(rhs) {
      assert_ro_binding(rhs)
      graph_learner_torch_configuration(self, "PipeOpTorchOptimizer", ".optimizer", "optimizer")
    },
    #' @field callbacks (`list()` of [`TorchCallback`]s)\cr
    #' The callbacks, i.e. those of the graph's
    #' [`PipeOpTorchCallbacks`][mlr_pipeops_torch_callbacks] or of its base [`LearnerTorch`].
    #' Read-only, the graph configures them.
    callbacks = function(rhs) {
      assert_ro_binding(rhs)
      graph_learner_torch_configuration(self, "PipeOpTorchCallbacks", ".callbacks", "callbacks") %??% list()
    }
  )
)

# The functions below take any `GraphLearner` whose base learner is a `LearnerTorch`, or recursively a `GraphLearner`
# of this kind. They do not rely on the methods of `GraphLearnerTorch`, because a `GraphLearner` contributes the
# `$graph_class` of its graph, so a `GraphLearnerTorch` can also be built around a plain `GraphLearner`.

# The dataset that the network of the GraphLearner `learner` receives when the learner is trained (`stage = "train"`)
# or predicts (`stage = "predict"`) on `task`. For the prediction phase, `learner` has to be trained.
graph_learner_torch_dataset = function(learner, task, stage) {
  # for training, the operators in front of the base learner are trained on copies, so the graph stays untrained
  graph = if (stage == "train") learner$graph else learner$graph_model
  po_learner = graph$pipeops[[torch_base_pipeop(learner)$id]]
  if (test_class(po_learner, "PipeOpTorchModel")) {
    return(torch_model_dataset(graph, po_learner, task, stage))
  }
  base_learner = torch_base_learner(learner, po_learner)
  input = graph_input_of(graph, po_learner$id, task, stage)
  if (test_class(base_learner, "GraphLearner")) {
    return(graph_learner_torch_dataset(base_learner, input, stage))
  }
  base_learner$dataset(input)
}

# The dataset of the network that the PipeOpTorchModel `po_model` of `graph` builds, see
# `graph_learner_torch_dataset()`.
torch_model_dataset = function(graph, po_model, task, stage) {
  # the operators behind the ingress only build the network's modules, which the data does not
  # need, so the graph is cut there instead of in front of the `PipeOpTorchModel`;
  # ingress operators on branches that are not selected return a NO_OP
  ingress_part = graph_ingress_part(graph, po_model$id)
  if (stage == "train") {
    md = Reduce(model_descriptor_union, discard(ingress_part$train(task), is_noop))
    return(task_dataset(
      md$task,
      feature_ingress_tokens = md$ingress,
      target_batchgetter = get_target_batchgetter(md$task),
      cache_data = po_model$param_set$values$cache_task_data %??% TRUE
    ))
  }
  # the ingress operators pass the task through during prediction, so these are the tasks that
  # the operators in front of them produced; they are merged just like `model_descriptor_union()`
  # merges the tasks of several ingress paths during training
  tasks = discard(ingress_part$predict(task), is_noop)
  po_model$learner_model$dataset(Reduce(function(task1, task2) {
    if (identical(task1, task2)) task1 else PipeOpFeatureUnion$new()$train(list(task1, task2))[[1L]] # nolint
  }, tasks))
}

# The object that the operator of the given class configures for the network of the GraphLearner `learner`, e.g. the
# `TorchLoss` of the `PipeOpTorchLoss` in front of its `PipeOpTorchModel`, or `NULL` if there is no such operator.
# If the base learner is a `LearnerTorch` instead, it is its field `learner_field`.
graph_learner_torch_configuration = function(learner, class, field, learner_field) {
  graph = learner$graph
  po_learner = graph$pipeops[[torch_base_pipeop(learner)$id]]
  if (test_class(po_learner, "PipeOpTorchModel")) {
    pos = keep(graph$pipeops[graph_upstream_ids(graph, po_learner$id)], function(po) test_class(po, class))
    if (length(pos) > 1L) {
      stopf("The network of GraphLearner '%s' is configured by more than one %s: %s.",
        learner$id, class, paste0("'", names(pos), "'", collapse = ", "))
    }
    return(if (length(pos)) get_private(pos[[1L]])[[field]])
  }
  base_learner = torch_base_learner(learner, po_learner)
  if (test_class(base_learner, "GraphLearner")) {
    return(graph_learner_torch_configuration(base_learner, class, field, learner_field))
  }
  base_learner[[learner_field]]
}

# The `PipeOp` of the GraphLearner `learner` that contains its active base learner.
torch_base_pipeop = function(learner) {
  pos = learner$base_learner(recursive = 1L, return_po = TRUE, return_all = TRUE)
  if (length(pos) == 1L) {
    return(pos[[1L]])
  }
  if (!length(pos)) {
    stopf("GraphLearner '%s' has no base learner.", learner$id)
  }
  stopf("GraphLearner '%s' has several active base learners (%s), but this needs exactly one. This happens for ensembles, and for branching if the selection of a PipeOpBranch is not set, e.g. because it is tuned.", # nolint
    learner$id, paste0("'", ids(pos), "'", collapse = ", "))
}

# The base learner in `po_learner`, the base learner `PipeOp` of the GraphLearner `learner`:
# a `LearnerTorch`, or a `GraphLearner` whose base learner is one.
torch_base_learner = function(learner, po_learner) {
  base_learner = po_learner$learner_model
  if (is.Multiplicity(base_learner)) {
    stopf("The base learner '%s' of GraphLearner '%s' was trained on a Multiplicity, which is not supported.",
      po_learner$id, learner$id)
  }
  if (!test_class(base_learner, "LearnerTorch") && !test_class(base_learner, "GraphLearner")) {
    stopf("The base learner '%s' of GraphLearner '%s' is not a LearnerTorch.", base_learner$id, learner$id)
  }
  base_learner
}

# The task that the operator `id` receives when the graph is trained or predicted on `task`.
graph_input_of = function(graph, id, task, stage) {
  edge = graph$edges[get("dst_id") == id]
  if (!nrow(edge)) {
    return(task)
  }
  outputs = graph_upstream_part(graph, edge$src_id)[[stage]](task)
  outputs[[paste0(edge$src_id, ".", edge$src_channel)]]
}

# The part of the graph that turns the task into the data of the network that the operator `id` builds, i.e. the
# `PipeOpTorchIngress` operators in front of it and everything that feeds into them.
graph_ingress_part = function(graph, id) {
  ingress = keep(graph$pipeops[graph_upstream_ids(graph, id)], function(po) test_class(po, "PipeOpTorchIngress"))
  graph_upstream_part(graph, names(ingress))
}

# The ids of the operators `ids` and of all operators that feed into them.
graph_upstream_ids = function(graph, ids) {
  repeat {
    parents = unique(graph$edges[get("dst_id") %in% ids][["src_id"]])
    new_ids = setdiff(parents, ids)
    if (!length(new_ids)) {
      return(ids)
    }
    ids = c(ids, new_ids)
  }
}

# The operators `ids` and everything that feeds into them.
graph_upstream_part = function(graph, ids) {
  ids = graph_upstream_ids(graph, ids)
  part = Graph$new()
  for (id in ids) {
    part$add_pipeop(graph$pipeops[[id]], clone = TRUE)
  }
  edges = graph$edges[get("src_id") %in% ids & get("dst_id") %in% ids]
  for (i in seq_len(nrow(edges))) {
    part$add_edge(
      src_id = edges$src_id[[i]], src_channel = edges$src_channel[[i]],
      dst_id = edges$dst_id[[i]], dst_channel = edges$dst_channel[[i]]
    )
  }
  part
}
