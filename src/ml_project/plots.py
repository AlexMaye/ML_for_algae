import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, RocCurveDisplay
import itertools
import pandas as pd
from cycler import cycler

CB_COLOR_CYCLE = ['#56B4E9', '#D55E00', '#009E73', '#CC79A7',
                   '#F0E442', '#0072B2',
                  '#E69F00', '#000000']

def plot_confusion_matrix(cm,
                          target_names,
                          title='Confusion matrix',
                          cmap=None,
                          normalize=True, shrink=1., font_size=10):
    """
    given a sklearn confusion matrix (cm), make a nice plot

    Arguments
    ---------
    cm:           confusion matrix from sklearn.metrics.confusion_matrix

    target_names: given classification classes such as [0, 1, 2]
                  the class names, for example: ['high', 'medium', 'low']

    title:        the text to display at the top of the matrix

    cmap:         the gradient of the values displayed from matplotlib.pyplot.cm
                  see http://matplotlib.org/examples/color/colormaps_reference.html
                  plt.get_cmap('jet') or plt.cm.Blues

    normalize:    If False, plot the raw numbers
                  If True, plot the proportions

    Usage
    -----
    plot_confusion_matrix(cm           = cm,                  # confusion matrix created by
                                                              # sklearn.metrics.confusion_matrix
                          normalize    = True,                # show proportions
                          target_names = y_labels_vals,       # list of names of the classes
                          title        = best_estimator_name) # title of graph

    Citation
    ---------
    http://scikit-learn.org/stable/auto_examples/model_selection/plot_confusion_matrix.html

    """

    accuracy = np.trace(cm) / float(np.sum(cm))
    misclass = 1 - accuracy

    if cmap is None:
        cmap = plt.get_cmap('Blues')

    if normalize:
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        # safe division: where row_sum==0 set row to zeros
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_plot = 100*cm.astype('float') / row_sums
        zero_rows = (row_sums.squeeze() == 0)
        if zero_rows.any():
            cm_plot[zero_rows, :] = 0.0
    else:
        cm_plot = cm

    plt.figure(figsize=(7, 7))
    vmin = 0.0
    vmax = 100.0 if normalize else cm_plot.max()
    im = plt.imshow(cm_plot, interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.colorbar(im, shrink=shrink)

    if target_names is not None:
        tick_marks = np.arange(len(target_names))
        plt.xticks(tick_marks, target_names, rotation=45)
        plt.yticks(tick_marks, target_names)


    thresh = cm_plot.max() / 1.25 if normalize else cm_plot.max() / 2.
    for i, j in itertools.product(range(cm_plot.shape[0]), range(cm_plot.shape[1])):
        if normalize:
            plt.rcParams.update({'font.size': font_size})
            plt.text(j, i, f"{cm_plot[i, j]:.0f}%",
                 horizontalalignment="center",
                 va='center',
                 color="white" if cm_plot[i, j] > thresh else "black")
        else:
            plt.text(j, i, "{:,}".format(cm_plot[i, j]),
                     horizontalalignment="center",
                     color="white" if cm_plot[i, j] > thresh else "black")

    plt.rcParams.update({'font.size': 10})
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label\naccuracy={:0.4f}; misclass={:0.4f}'.format(accuracy, misclass))
    plt.show()

def plot_predictions(final_df: pd.DataFrame, y_test:pd.Series, y_pred:np.ndarray, title: str):
    """
    Plots TP, FP, TN and FN for a binary classification task by aggregating predictions monthly.
    
    :param final_df: original dataframe before the split, with a datetime index. 
    :type final_df: pd.DataFrame
    :param y_test: test labels
    :type y_test: pd.Series
    :param y_pred: predictions made by the model (must be binary, no probabilities!). 1D array is expected
    :type y_pred: np.ndarray
    :param title: title of the plot.
    :type title: str
    """
    
    df = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred}, index=final_df.iloc[y_test.index].index)
    # -------------------------------------------------------------------

    # Ensure index is a DatetimeIndex
    df.index = pd.to_datetime(df.index)

    # compute confusion-component indicator columns
    df["TP"] = ((df["y_true"] == 1) & (df["y_pred"] == 1)).astype(int)
    df["FP"] = ((df["y_true"] == 0) & (df["y_pred"] == 1)).astype(int)
    df["TN"] = ((df["y_true"] == 0) & (df["y_pred"] == 0)).astype(int)
    df["FN"] = ((df["y_true"] == 1) & (df["y_pred"] == 0)).astype(int)

    # Aggregate by month (end-of-month) and get counts
    monthly = df.resample("ME").sum()[["TP", "FP", "TN", "FN"]]
    monthly = monthly[monthly.sum(axis=1) > 0]

    # --- Plotting: grouped bar chart ---
    fig, ax = plt.subplots(figsize=(12, 5))
    ax=plt.gca()
    ax.set_prop_cycle(cycler(color=CB_COLOR_CYCLE))

    x = np.arange(len(monthly))
    width = 0.18  # bar width (in "index units")

    ax.bar(x - 1.5*width, monthly["TP"], width, label="TP")
    ax.bar(x - 0.5*width, monthly["FP"], width, label="FP")
    ax.bar(x + 0.5*width, monthly["TN"], width, label="TN")
    ax.bar(x + 1.5*width, monthly["FN"], width, label="FN")

    # x-axis tick labels -> formatted month-year
    xticks = [d.strftime("%Y-%m") for d in monthly.index]
    ax.set_xticks(x)
    ax.set_xticklabels(xticks, rotation=45, ha="right")

    ax.set_xlabel("Month")
    ax.set_ylabel("Count")
    ax.set_title("Monthly counts of TP / FP / TN / FN\n"+title)
    ax.legend()

    fig.tight_layout()
    plt.show()

def plot_pr_roc(y_test, y_probs, models_names):
    """
    plots the precision recall curve for one or several predictions and models.
    y_test can either be a list of numpy arrays or a numpy array. The same goes for y_probs.
    The function manages if there are different lengths of y_test depending on the model.
    
    :param y_test: holds the true labels
    :param y_probs: Description
    :param models_names: Description
    """

    if not all(isinstance(elem, list) or isinstance(elem, np.ndarray) for elem in y_probs):
        if isinstance(y_probs, list) or isinstance(y_probs, np.ndarray): # Only one model 
            assert len(y_test) == len(y_probs), "Test and predicted probs do not have the same length"
            
            pos_rate = y_test.mean()

            if len(y_probs.shape)==2:
                y_probs = y_probs[:, 1]
            if isinstance(models_names, list):
                model_name = models_names[0]
            elif isinstance(models_names, str):
                model_name = models_names
            else:
                print('Unhandled data type for models name')
                return
            ap = average_precision_score(y_test, y_probs)
            precision, recall, _ = precision_recall_curve(y_test, y_probs)

            fig = plt.figure(figsize=(7, 7))
            ax=plt.gca()
            ax.set_prop_cycle(cycler(color=CB_COLOR_CYCLE))
            ax.step(recall, precision, where='post', label=f'PR curve {model_name} (AP={ap:.3f})')
            ax.hlines(pos_rate, 0, 1, colors='k', linestyles='--', label=f'Chance level (pos rate={pos_rate:.3f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.ylim([pos_rate*0.95, 1.01])
            plt.xlim([0., 1.01])
            plt.legend()
            plt.title('Precision-Recall curve')
            ax.grid(True)
            plt.show()

            plt.figure(figsize=(7, 7))
            ax = plt.gca()
            ax.set_prop_cycle(cycler(color=CB_COLOR_CYCLE))
            RocCurveDisplay.from_predictions(y_test,  y_probs, name=f'{model_name}', ax=ax)
            
            ax.plot([0,1],[0,1],'--', color='k')  # diagonal
            ax.set_title('ROC Curve')
            ax.grid(True)
            plt.show()

        else:
            print('Unhandled data type. Please make sure that y_probs is' \
            'a list of lists, a list of numpy arrays or a list.')
            return
        
    else: # There are several models
        assert len(y_probs)==len(models_names), "There are more predictions then model names."
        multi_y_true = isinstance(y_test[0], list) or isinstance(y_test[0], np.ndarray) # Check if there are several y_test
        
        if not multi_y_true:
            this_y = y_test
            pos_rate = np.mean(this_y)
            pass
        
        fig = plt.figure(figsize=(7, 7))
        ax=plt.gca()
        ax.set_prop_cycle(cycler(color=CB_COLOR_CYCLE))
        for j,y in enumerate(y_probs):
            if multi_y_true: # If there are multiple y_test
                i = 0
                pos_rate = np.mean(y_test[0])
                while len(y_test[i])!=len(y): # Look for the corresponding predictions
                    i+=1
                    assert i<len(y_test), "No matching test set was found for the provided predictions."
                this_y = y_test[i]
                pass
            else: # Otherwise take the first one
                pass
            
            precision, recall, _ = precision_recall_curve(this_y, y_probs[j])
            ap = average_precision_score(this_y, y_probs[j])
            
            ax.step(recall, precision, where='post', label=f'PR curve {models_names[j]} (AP={ap:.3f})')
        ax.hlines(pos_rate, 0, 1, colors='k', linestyles='--', label=f'Chance level (pos rate={pos_rate:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.ylim([pos_rate*0.95, 1.01])
        plt.xlim([0., 1.01])
        plt.legend()
        plt.title('Precision-Recall curve')
        ax.grid(True)
        plt.show()

        fig = plt.figure(figsize=(7, 7))
        ax=plt.gca()
        ax.set_prop_cycle(cycler(color=CB_COLOR_CYCLE))
        for j,y in enumerate(y_probs):
            if multi_y_true:
                i = 0
                pos_rate = y_test[0].mean()
                while len(y_test[i])!=len(y):
                    i+=1
                    assert i<len(y_test), "No matching test set was found for the provided predictions."
                this_y = y_test[i]
                pass
            
            RocCurveDisplay.from_predictions(this_y,  y_probs[j], name=f'{models_names[j]}', ax=ax)

            
        ax.plot([0,1],[0,1],'--', color='k')  # diagonal
        ax.set_title('ROC Curve (All Models)')
        ax.grid(True)
        plt.show()