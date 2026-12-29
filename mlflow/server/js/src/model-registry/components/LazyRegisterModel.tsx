import React from 'react';
import type { ComponentProps } from 'react';
import { Button } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { SectionErrorBoundary } from '../../common/components/error-boundaries/SectionErrorBoundary';
import type { RegisterModel as RegisterModelComponent } from './RegisterModel';

export type RegisterModelProps = ComponentProps<typeof RegisterModelComponent>;

const RegisterModel = React.lazy(() => import('./RegisterModel').then((module) => ({ default: module.RegisterModel })));

const RegisterModelButtonPlaceholder = ({ buttonType }: Pick<RegisterModelProps, 'buttonType'>) => (
  <div className="register-model-btn-wrapper">
    <Button
      componentId="mlflow.register_model.lazy_placeholder_button"
      className="register-model-btn"
      type={buttonType}
      disabled
    >
      <FormattedMessage
        defaultMessage="Register model"
        description="Button text to register the model for deployment"
      />
    </Button>
  </div>
);

export const LazyRegisterModel = (props: RegisterModelProps) => (
  <SectionErrorBoundary>
    <React.Suspense
      fallback={props.showButton === false ? null : <RegisterModelButtonPlaceholder buttonType={props.buttonType} />}
    >
      <RegisterModel {...props} />
    </React.Suspense>
  </SectionErrorBoundary>
);
